# SPDX-License-Identifier: Apache-2.0
"""Generate the synthetic ``tiktoken.model`` fixture vocabulary.

The vendored Qwen4Tokenizer hardcodes ``n_words == 248320`` (248044 base
ranks + 276 special slots), so the fixture vocab must have that many base
entries -- but it needs no real BPE data:

* ranks 0..255 are the single-byte tokens. tiktoken's Rust core panics on
  any text a rank cannot represent, and chat-template scaffolding contains
  arbitrary bytes, so byte-level coverage is the minimum that encodes.
* ranks 256..248043 are unique filler tokens; no test decodes them.
* the 33 special tokens come from ``tokenizer_config.json``'s
  ``added_tokens_decoder`` at their real ids, exactly as in production.

Writing the file takes ~40 ms; committing 2.7 MB of filler would not.
"""

from __future__ import annotations

import base64

from pathlib import Path

N_BASE_RANKS = 248044


def write_synthetic_vocab(path: Path) -> None:
    """Write a synthetic tiktoken BPE file satisfying the Qwen4 tokenizer."""
    lines = [
        base64.b64encode(bytes([b])).decode() + " " + str(b) for b in range(256)
    ]
    for rank in range(256, N_BASE_RANKS):
        raw = bytes(
            [65 + (rank % 26), 97 + ((rank // 26) % 26), 48 + (rank % 10),
             rank & 0xFF, (rank >> 8) & 0xFF]
        )
        lines.append(base64.b64encode(raw).decode() + " " + str(rank))
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1])
    write_synthetic_vocab(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")