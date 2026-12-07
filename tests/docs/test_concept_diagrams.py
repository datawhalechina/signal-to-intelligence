"""Check that concept diagrams work in source Markdown and on narrow screens."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
DIAGRAMS = DOCS / "public/diagrams"
CASES = (
    ("tutorial-concept-connections.svg", "00_introduction/01_overview.md"),
    ("ch07-alignment-correspondences.svg", "07_multimodal_llm/02_signal_language_alignment.md"),
    ("ch05-llm-prediction-generation.svg", "05_llm_basics/README.md"),
    ("ch07-text-to-multimodal.svg", "07_multimodal_llm/03_multimodal_architecture.md"),
    ("ch07-visual-language-interface.svg", "07_multimodal_llm/03_multimodal_architecture.md"),
)


@pytest.mark.parametrize("filename,document", CASES)
def test_concept_diagram_has_a_scroll_region_and_a_direct_source_link(filename, document):
    source = DOCS / document
    text = source.read_text(encoding="utf-8")
    relative = f"../public/diagrams/{filename}"
    target = re.escape(relative)
    regions = re.findall(r'<div\b([^>]*\bclass="concept-diagram"[^>]*)>(.*?)</div>', text, re.S)
    attrs, = [attrs for attrs, content in regions if re.search(rf"!\[[^]\n]+\]\({target}\)", content)]
    assert 'tabindex="0"' in attrs and 'role="region"' in attrs
    assert re.search(r'aria-label="[^"]+"', attrs)
    assert re.search(rf"(?<!!)\[[^]\n]+\]\({target}\)", text)
    assert (source.parent / relative).resolve() == DIAGRAMS / filename
    assert (source.parent / relative).is_file()


def test_chapter_seven_images_use_portable_source_paths():
    images = []
    for source in (DOCS / "07_multimodal_llm").rglob("*.md"):
        for reference in re.findall(r"!\[[^]]*\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
            assert not reference.startswith("/"), (source, reference)
            assert reference.isascii(), (source, reference)
            target = (source.parent / reference).resolve()
            assert target.is_relative_to(DIAGRAMS) or target.is_relative_to(ROOT / "assets")
            assert target.is_file(), (source, reference)
            images.append(target)
    assert images


def test_audio_lesson_links_alignment_and_numbers_figures_in_reading_order():
    lesson = (DOCS / "07_multimodal_llm/02_signal_language_alignment.md").read_text(encoding="utf-8")
    assert "](../05_llm_basics/05_rl_alignment.md)" in lesson
    labels = [int(n) for n in re.findall(r"\*图\s*7\.2-(\d+)\s*[：:]", lesson)]
    assert labels and labels == list(range(1, len(labels) + 1))


def test_scrollable_figures_override_the_viewport_height_cap_only_in_their_container():
    css = (DOCS / ".vitepress/theme/custom.css").read_text(encoding="utf-8")
    container = re.search(r"\.vp-doc \.concept-diagram\s*\{([^}]+)\}", css).group(1)
    image = re.search(r"\.vp-doc \.concept-diagram img\s*\{([^}]+)\}", css).group(1)
    assert re.search(r"overflow-x\s*:\s*auto", container)
    assert re.search(r"max-height\s*:\s*none", image)
    assert re.search(r"min-width\s*:\s*[1-9]\d*px", image)
