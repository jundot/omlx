import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
BASE = (ROOT / "omlx_web/templates/base.html").read_text(encoding="utf-8")
THEME = (ROOT / "omlx_web/static/css/theme.css").read_text(encoding="utf-8")
TAILWIND = (ROOT / "omlx_web/static/css/tailwind.css").read_text(encoding="utf-8")
PAGES = sorted((ROOT / "omlx_web/templates").rglob("*.html")) + sorted(
    (ROOT / "omlx_web/static/js").glob("*.js")
)


def _palette_hex(name: str) -> str:
    channels = re.search(rf"--palette-{re.escape(name)}:\s*(\d+) (\d+) (\d+);", THEME)
    assert channels is not None
    return "#" + "".join(f"{int(value):02x}" for value in channels.groups())


def _css_color(stylesheet: str, selector: str, property_name: str) -> str:
    rule = re.search(rf"{selector}\s*\{{([^}}]*)\}}", stylesheet, re.DOTALL)
    assert rule is not None
    color = re.search(
        rf"{re.escape(property_name)}:\s*rgb\(var\(--palette-([a-z0-9-]+)\)\)",
        rule.group(1),
    )
    assert color is not None
    return _palette_hex(color.group(1))


def _relative_luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(first: str, second: str) -> float:
    first_luminance = _relative_luminance(first)
    second_luminance = _relative_luminance(second)
    lighter = max(first_luminance, second_luminance)
    darker = min(first_luminance, second_luminance)
    return (lighter + 0.05) / (darker + 0.05)


def test_focus_ring_uses_theme_aware_two_pixel_outline():
    focus_rule = re.search(
        r"\[data-enhanced-readability\] :focus-visible[^{]*\{([^}]*)\}",
        BASE,
        re.DOTALL,
    )
    assert focus_rule is not None
    assert "outline: 2px solid var(--focus-ring-color) !important" in focus_rule.group(
        1
    )
    assert "var(--text-primary" not in focus_rule.group(1)


def test_focus_ring_contrasts_with_login_backgrounds():
    light_ring = _css_color(THEME, r":root", "--focus-ring-color")
    dark_ring = _css_color(THEME, r'\[data-theme="dark"\]', "--focus-ring-color")
    dark_page = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    dark_control = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-secondary")
    assert _contrast_ratio(light_ring, "#ffffff") >= 3
    assert _contrast_ratio(dark_ring, dark_page) >= 3
    assert _contrast_ratio(dark_ring, dark_control) >= 3


@pytest.mark.parametrize("mode", [r":root", r'\[data-theme="dark"\]'])
def test_syntax_colours_contrast_with_the_code_background(mode):
    hljs = (ROOT / "omlx_web/static/css/hljs-theme.css").read_text(encoding="utf-8")
    code_bg = _css_color(THEME, mode, "--code-bg")
    for token in set(re.findall(r"(?<![-\w])color:\s*var\(--([a-z-]+)\)", hljs)):
        colour = _css_color(THEME, mode, f"--{token}")
        assert _contrast_ratio(colour, code_bg) >= 4.3, token


SCALES = {
    r"text-(?:\[.*|caption|xs|sm|base|lg|xl|\dxl|display)": (
        r"text-(?:caption|xs|sm|base|lg|2xl|display)"
    ),
    r"font-(?:thin|extralight|light|normal|medium|semibold|bold|extrabold|black)": (
        r"font-(?:normal|medium|semibold)"
    ),
    r"leading-.*": r"(?!)",
    r"tracking-(?!\[).*": r"tracking-(?:tight|wider)",
    r"text-(?:neutral|gray|slate|zinc|stone)-\d+": r"text-neutral-(?:500|600|900)",
    r"rounded(?:-.*)?": r"rounded(?:-[tblr]{1,2})?(?:-(?:lg|xl|2xl|full))?",
    r"-?gap-.*": r"gap(?:-[xy])?-(?:0|0\.5|1|1\.5|2|3|4|6|8)",
    r"opacity-.*": r"opacity-(?:0|50|100)",
    r"shadow(?:-.*)?": r"shadow-(?:sm|lg|2xl)",
    r"duration-.*": r"duration-300",
    r"transition(?:-.*)?": r"transition-(?:colors|transform|opacity|\[width\])",
    r"animate-.*": r"animate-(?:spin|pulse|ping)",
    r"(?:bg|text|border)-(?:orange|yellow|lime|emerald|teal|cyan|sky|indigo|violet"
    r"|purple|fuchsia|pink|rose)-.*": r"(?!)",
}
CLASS_VALUE = re.compile(r"(?<![\w-])(?::?class|x-transition:[\w-]+)=\"([^\"]*)\"")
CLASS_NAME = re.compile(r"(?<![\w.$-])(?:[a-z-]+:)*(-?[a-z][\w.\[\]%-]*)")


def _off_scale(source: str) -> list[str]:
    names = {
        name
        for value in CLASS_VALUE.findall(source)
        for name in CLASS_NAME.findall(value)
    }
    return sorted(
        name
        for name in names
        for family, steps in SCALES.items()
        if re.fullmatch(family, name) and not re.fullmatch(steps, name)
    )


def test_templates_stay_on_the_scales():
    stray = {
        str(page.relative_to(ROOT)): names
        for page in PAGES
        if page.suffix == ".html"
        and (names := _off_scale(page.read_text(encoding="utf-8")))
    }
    assert not stray, stray


@pytest.mark.parametrize(
    "stray",
    ["text-[11px]", "font-bold", "leading-relaxed", "text-neutral-400", "rounded-md"]
    + ["gap-2.5", "disabled:opacity-40", "duration-500", "transition-all"]
    + ["shadow-md", "bg-purple-50", "animate-fade-in-up"],
)
def test_a_class_off_the_scales_is_reported(stray):
    assert _off_scale(f'<p class="flex {stray}">') == [stray.split(":")[-1]]


CONTROL = re.compile(
    r"<(button|select|textarea|input)\b((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>"
)
COMPONENTS = {
    "btn",
    "model-status",
    "icon-btn",
    "segmented__item",
    "switch",
    "field",
    "radio",
    "option",
    "menu__item",
    "text-link",
    "hint",
    "card__head",
    "eyebrow",
    "settings-rail__item",
    "dash-block-remove",
    "log-action",
    "response-tab",
    "response-tab-delete",
    "composer-pill",
    "composer-icon-btn",
    "composer-menu-item",
    "image-modal-close",
    "theme-hex-input",
    "inline-edit-textarea",
    "composer-input",
    "console",
    "disclosure",
}


def test_controls_use_a_shared_component():
    stray = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        for tag, attrs in CONTROL.findall(page.read_text(encoding="utf-8")):
            value = re.search(r"(?<![\w:-])class=\"([^\"]*)\"", attrs)
            names = value.group(1).split() if value else []
            native = re.search(r"type=\"(?:checkbox|radio|range|color|file)\"", attrs)
            if native or "{{" in " ".join(names) or COMPONENTS & set(names):
                continue
            stray.append(f"{page.relative_to(ROOT)}: <{tag}> {' '.join(names)[:90]}")
    assert not stray, "\n".join(stray)


class TextControls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.open = []
        self.renamed = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for control in self.open:
            control["text"] |= "x-text" in attrs
        if tag in {"button", "a"}:
            self.open.append({"attrs": attrs, "text": "x-text" in attrs})

    def handle_data(self, data):
        if re.sub(r"\{[#%].*?[#%]\}", "", data, flags=re.DOTALL).strip():
            for control in self.open:
                control["text"] = True

    def handle_endtag(self, tag):
        if tag not in {"button", "a"} or not self.open:
            return
        control = self.open.pop()
        names = {name.lstrip(":") for name in control["attrs"]}
        if control["text"] and {"aria-label", "data-tip"} <= names:
            self.renamed.append(self.getpos()[0])


def test_a_tooltip_does_not_rename_a_control_with_text():
    renamed = {}
    for page in PAGES:
        if page.suffix == ".html":
            parser = TextControls()
            parser.feed(page.read_text(encoding="utf-8"))
            if parser.renamed:
                renamed[page.name] = parser.renamed
    assert not renamed


def test_state_classes_win_over_the_resting_variant():
    source = (ROOT / "src/input.css").read_text(encoding="utf-8")
    order = [
        source.index(f".btn--{name} {{") for name in ("secondary", "primary", "danger")
    ]
    assert order == sorted(order)
    assert not re.findall(r"^    \.(?:btn|icon-btn):hover", source, re.MULTILINE)


def test_hover_menus_bridge_the_gap_to_their_button():
    navbar = (ROOT / "omlx_web/templates/dashboard/_navbar.html").read_text(
        encoding="utf-8"
    )
    opened = re.findall(r'@mouseleave="\w+Dropdown = false"', navbar)
    assert (
        len(opened) == len(re.findall(r'class="[^"]*\bmenu menu--hover\b', navbar)) == 4
    )


def test_light_status_fills_have_a_dark_step():
    status = (ROOT / "omlx_web/static/css/status.css").read_text(encoding="utf-8")
    used = set()
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        used |= set(re.findall(r"\bbg-(?:green|amber|red|blue)-100\b", source))
    assert used
    assert not {name for name in used if f'[data-theme="dark"] .{name} ' not in status}


def test_no_component_is_compiled_as_important():
    source = (ROOT / "src/input.css").read_text(encoding="utf-8")
    components = set(re.findall(r"\.([a-z][\w-]*)", source))
    assert not components & set(re.findall(r"\.\\!([a-z][\w-]*)", TAILWIND))


def test_dashboard_methods_have_unique_names():
    source = (ROOT / "omlx_web/static/js/dashboard.js").read_text(encoding="utf-8")
    names = re.findall(r"^ {12}(?:async )?(\w+)\([^)]*\) \{$", source, re.MULTILINE)
    assert len(names) > 300
    assert sorted(names) == sorted(set(names))


def test_the_step_below_xs_reaches_the_compiled_stylesheet():
    assert ".text-caption{font-size:10px;line-height:1rem}" in TAILWIND


class _SwallowedTagParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.swallowed = []

    def handle_starttag(self, tag, attrs):
        if any("<" in name for name, _ in attrs):
            self.swallowed.append(f"line {self.getpos()[0]}: <{tag}>")


def test_start_tags_close_before_the_next_element():
    # A start tag missing its ">" reads the next element as attribute names,
    # which hides icons such as the copy-button SVG.
    broken = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _SwallowedTagParser()
        parser.feed(page.read_text(encoding="utf-8"))
        broken += [f"{page.relative_to(ROOT)} {item}" for item in parser.swallowed]
    assert not broken, "\n".join(broken)


SWITCH = re.compile(r"<button\b[^>]*\bclass=\"switch\b[^>]*>", re.DOTALL)
DTYPE = re.compile(r"<button\b[^>]*\boqDtype\b[^>]*>", re.DOTALL)


def test_toggle_controls_expose_their_state():
    # Switches and the dtype buttons paint their state in colour only, so a
    # screen reader hears "button" whatever their state.
    unexposed = []
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        tags = [tag for tag in SWITCH.findall(source) if "aria-checked" not in tag]
        tags += [tag for tag in DTYPE.findall(source) if "aria-pressed" not in tag]
        unexposed += [
            f"{page.relative_to(ROOT)} {' '.join(tag.split())}" for tag in tags
        ]
    assert not unexposed, "state is not exposed for:\n" + "\n".join(unexposed)


class _ColorStepParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.offenders = []

    def handle_starttag(self, tag, attrs):
        classes = " ".join(v or "" for name, v in attrs if name in ("class", ":class"))
        steps = set(re.findall(r"[\w:-]+", classes))
        if (
            ("text-red-500" in steps and tag not in ("i", "button"))
            or {"bg-neutral-900", "hover:bg-neutral-700"} <= steps
            or "hover:bg-neutral-150" in steps
        ):
            self.offenders.append(f"line {self.getpos()[0]}: <{tag}> {classes}")


def test_error_text_and_hovers_use_a_readable_color_step():
    offenders = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _ColorStepParser()
        parser.feed(page.read_text(encoding="utf-8"))
        offenders += [f"{page.relative_to(ROOT)} {item}" for item in parser.offenders]
    assert not offenders, "\n".join(offenders)
