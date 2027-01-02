# SPDX-License-Identifier: Apache-2.0
"""Per-kernel trimming of Metal kernel headers.

mx.fast.metal_kernel() copies the header and source strings into a fresh
kernel object on every call. The DeepSeek V4.1 decode kernels share headers
of 26-48 KB built from many helpers that a given kernel does not use. This
module keeps only the header chunks reachable from the identifiers that a
kernel's own source references, before the call reaches MLX.
"""

import logging
import re
from functools import lru_cache

import mlx.core as mx

logger = logging.getLogger(__name__)

_IDENT = re.compile(r"[A-Za-z_]\w*")
_KEYWORDS = frozenset(
    {
        "alignof",
        "and",
        "auto",
        "bfloat16_t",
        "bool",
        "char",
        "class",
        "const",
        "constant",
        "constexpr",
        "decltype",
        "defined",
        "delete",
        "device",
        "double",
        "enum",
        "explicit",
        "false",
        "float",
        "float16_t",
        "for",
        "fragment",
        "half",
        "if",
        "inline",
        "int",
        "kernel",
        "long",
        "mutable",
        "namespace",
        "new",
        "not",
        "operator",
        "or",
        "private",
        "protected",
        "ptrdiff_t",
        "public",
        "register",
        "return",
        "short",
        "sizeof",
        "size_t",
        "static",
        "static_assert",
        "struct",
        "switch",
        "template",
        "thread",
        "threadgroup",
        "true",
        "typedef",
        "typename",
        "uchar",
        "uint",
        "ulong",
        "union",
        "unknown",
        "ushort",
        "using",
        "vertex",
        "virtual",
        "void",
        "volatile",
        "while",
    }
)
_MIN_HEADER_BYTES = 4096
_INSTALLED = False


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def _scan_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return the index just past the balanced pair starting at text[start]."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 1 if text[i] != "\\" else 2
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _drop_template_prefix(code: str) -> str:
    """Return code without a leading template parameter list."""
    s = code.lstrip()
    while True:
        m = re.match(r"template\s*<", s)
        if not m:
            return s
        i = m.end() - 1
        depth = 0
        n = len(s)
        while i < n:
            c = s[i]
            if c == "<":
                depth += 1
            elif c == ">":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            elif c == '"':
                i += 1
                while i < n and s[i] != '"':
                    i += 1 if s[i] != "\\" else 2
            i += 1
        s = s[i:].lstrip()


def _chunk_name(code: str) -> tuple[str | None, str]:
    """Name and kind of a chunk's comment-stripped code."""
    c = code.strip()
    m = re.match(r"#\s*define\s+(\w+)", c)
    if m:
        return m.group(1), "macro"
    if c.startswith("#"):
        return None, "preproc"
    if re.match(r"namespace\b", c):
        return None, "namespace"
    if c == "}" or c.startswith("} //"):
        return None, "close"
    if re.match(r"using\s+namespace\b", c):
        return None, "using_ns"
    c = _drop_template_prefix(c)
    if re.match(r"namespace\b", c):
        return None, "namespace"
    if re.match(r"using\s+namespace\b", c):
        return None, "using_ns"
    m = re.match(r"using\s+(\w+)\s*=", c)
    if m:
        return m.group(1), "using"
    m = re.search(r"\b(?:struct|class|union|enum(?:\s+class)?)\s+(\w+)", c)
    if m:
        return m.group(1), "type"
    s = re.sub(r"__attribute__\s*\(\(.*?\)\)", " ", c, flags=re.S)
    s = re.sub(r"\[\[.*?\]\]", " ", s)
    if "{" in s:
        names = [
            mm.group(1)
            for mm in re.finditer(r"(\w+)\s*\(", s.split("{", 1)[0])
            if mm.group(1) not in _KEYWORDS
        ]
        if names:
            return names[-1], "func"
    m = re.match(r"(?:[\w:]+\s+)+(\w+)\s*(?:\[[^\]]*\])?\s*=", c)
    if m:
        return m.group(1), "var"
    return None, "other"


def split_chunks(header: str) -> list[dict]:
    """Split a header into top-level chunks, descending into namespace bodies."""
    out: list[dict] = []
    n = len(header)

    def add(text: str, code: str, name: str | None, kind: str, always: bool) -> None:
        out.append(dict(text=text, code=code, name=name, kind=kind, always=always))

    def parse_scope(pos: int) -> int:
        pending = ""
        while pos < n:
            while pos < n:
                c = header[pos]
                if c.isspace():
                    pending += c
                    pos += 1
                elif c == "/" and pos + 1 < n and header[pos + 1] == "/":
                    j = header.find("\n", pos)
                    j = n if j < 0 else j + 1
                    pending += header[pos:j]
                    pos = j
                elif c == "/" and pos + 1 < n and header[pos + 1] == "*":
                    j = header.find("*/", pos + 2)
                    j = n if j < 0 else j + 2
                    pending += header[pos:j]
                    pos = j
                else:
                    break
            if pos >= n:
                if pending.strip():
                    add(pending, "", None, "preproc", True)
                return pos
            start = pos
            if header[pos] == "#":
                j = pos
                while j < n:
                    k = header.find("\n", j)
                    if k < 0:
                        j = n
                        break
                    if header[k - 1] == "\\":
                        j = k + 1
                        continue
                    j = k + 1
                    break
                code = _strip_comments(header[start:j])
                name, kind = _chunk_name(code)
                add(pending + header[start:j], code, name, kind, True)
                pending = ""
                pos = j
                continue
            if header[pos] == "}":
                k = header.find("\n", pos)
                k = n if k < 0 else k + 1
                add(pending + header[start:k], "}", None, "close", True)
                return k
            p = pos
            brace = None
            while p < n:
                c = header[p]
                if c == "/" and p + 1 < n and header[p + 1] == "/":
                    j = header.find("\n", p)
                    p = n if j < 0 else j + 1
                    continue
                if c == "/" and p + 1 < n and header[p + 1] == "*":
                    j = header.find("*/", p + 2)
                    p = n if j < 0 else j + 2
                    continue
                if c == '"':
                    p += 1
                    while p < n and header[p] != '"':
                        p += 1 if header[p] != "\\" else 2
                    p += 1
                    continue
                if c == "(":
                    p = _scan_balanced(header, p, "(", ")")
                    continue
                if c == "[":
                    p = _scan_balanced(header, p, "[", "]")
                    continue
                if c == ";":
                    p += 1
                    break
                if c == "{":
                    brace = p
                    break
                p += 1
            if brace is not None:
                decl = header[start:brace]
                if re.match(r"\s*namespace\b", _strip_comments(decl)):
                    add(
                        pending + header[start : brace + 1],
                        _strip_comments(decl),
                        None,
                        "namespace",
                        True,
                    )
                    pending = ""
                    pos = parse_scope(brace + 1)
                    continue
                end = _scan_balanced(header, brace, "{", "}")
                q = end
                while q < n and header[q] in " \t":
                    q += 1
                if q < n and header[q] == ";":
                    end = q + 1
                code = _strip_comments(header[start:end])
                name, kind = _chunk_name(code)
                add(pending + header[start:end], code, name, kind, False)
                pending = ""
                pos = end
                continue
            code = _strip_comments(header[start:p])
            name, kind = _chunk_name(code)
            always = name is None and kind in ("preproc", "using_ns", "other")
            add(pending + header[start:p], code, name, kind, always)
            pending = ""
            pos = p
        return pos

    parse_scope(0)
    return out


def trim_header(header: str, source: str) -> str:
    """Return the chunks of header reachable from identifiers in source."""
    chunks = split_chunks(header)
    by_name: dict[str, list[int]] = {}
    for idx, ch in enumerate(chunks):
        if ch["name"]:
            by_name.setdefault(ch["name"], []).append(idx)

    def idents(text: str) -> set[str]:
        return set(_IDENT.findall(_strip_comments(text)))

    need = idents(source)
    keep = [False] * len(chunks)
    for idx, ch in enumerate(chunks):
        if ch["always"]:
            keep[idx] = True
            need |= idents(ch["code"])
    changed = True
    while changed:
        changed = False
        for name in list(need):
            for idx in by_name.get(name, ()):
                if not keep[idx]:
                    keep[idx] = True
                    changed = True
                    need |= idents(chunks[idx]["code"])
    return "".join(ch["text"] for ch, k in zip(chunks, keep, strict=True) if k)


def install() -> None:
    """Trim headers of 4 KB and larger passed to mx.fast.metal_kernel()."""
    global _INSTALLED
    if _INSTALLED:
        return
    orig = mx.fast.metal_kernel
    seen: set[str] = set()

    @lru_cache(maxsize=256)
    def _trim(header: str, source: str) -> str:
        return trim_header(header, source)

    def wrapped(*args, **kwargs):
        header = kwargs.get("header")
        source = kwargs.get("source")
        if header is None and len(args) > 4:
            header = args[4]
        if source is None and len(args) > 3:
            source = args[3]
        if header and source and len(header) >= _MIN_HEADER_BYTES:
            trimmed = _trim(header, source)
            name = kwargs.get("name") or (args[0] if args else "?")
            if name not in seen:
                seen.add(name)
                logger.info(
                    "kernel_trim: %s header %d -> %d (-%d%%)",
                    name,
                    len(header),
                    len(trimmed),
                    100 - len(trimmed) * 100 // len(header),
                )
            if "header" in kwargs or len(args) <= 4:
                kwargs["header"] = trimmed
            else:
                args = (*args[:4], trimmed, *args[5:])
        return orig(*args, **kwargs)

    _INSTALLED = True
    mx.fast.metal_kernel = wrapped
