"""CSS scope guardrails; actual layout and controls also need browser checks."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CSS = ROOT / "docs/.vitepress/theme/custom.css"


def narrow_navigation_styles():
    text = CSS.read_text()
    start = text.index("@media (max-width: 959px)")
    # Collect this nested block without treating an inner rule's brace as its end.
    opening = text.index("{", start)
    depth = 1
    for end in range(opening + 1, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[opening + 1:end]
    raise AssertionError("unclosed media query")


def rules():
    return {selector.strip(): declarations for selector, declarations in
            re.findall(r"([^{}]+)\{([^{}]+)\}", narrow_navigation_styles())}


def test_mobile_title_shrinks_without_squeezing_controls():
    styles = rules()
    title = styles[".VPNavBar > .wrapper > .container > .title"]
    controls = styles[".VPNavBar > .wrapper > .container > .content"]
    assert "flex: 1 1 auto" in title
    assert "min-width: 0" in title
    assert "flex: 0 0 auto" in controls
    assert "min-width: 0" in styles[".VPNavBar .VPNavBarTitle"]
    assert "min-width: 0" in styles[".VPNavBar .VPNavBarTitle .title"]


def test_truncation_is_limited_to_navigation_title_text():
    styles = rules()
    assert all(selector.startswith(".VPNavBar ") for selector in styles)
    span = styles[".VPNavBar .VPNavBarTitle .title > span"]
    for declaration in ("min-width: 0", "overflow: hidden", "text-overflow: ellipsis", "white-space: nowrap"):
        assert declaration in span
    assert "overflow-x: hidden" not in narrow_navigation_styles()
    assert "display: none" not in narrow_navigation_styles()


def test_full_tutorial_title_is_not_replaced_with_a_short_mobile_name():
    title = (ROOT / "README.md").read_text().splitlines()[0].removeprefix("# ")
    config = (ROOT / "docs/.vitepress/config.mts").read_text()
    assert f'title: "{title}"' in config
    assert "siteTitle:" not in config
