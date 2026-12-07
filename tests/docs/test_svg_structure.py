"""Check SVG metadata and keep diagram arrowheads clear of cards."""

from pathlib import Path
import re
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[2]
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
DIAGRAM_DIR = ROOT / "docs/public/diagrams"


def test_all_maintained_svg_diagrams_are_accessible_and_scalable():
    diagram_paths = sorted(DIAGRAM_DIR.glob("*.svg"))

    assert diagram_paths
    for diagram_path in diagram_paths:

        root = ElementTree.parse(diagram_path).getroot()
        assert root.tag == f"{SVG_NAMESPACE}svg"
        assert root.attrib.get("role") == "img"
        assert root.attrib.get("viewBox")
        for tag in ("title", "desc"):
            element = root.find(f"{SVG_NAMESPACE}{tag}")
            assert element is not None and "".join(element.itertext()).strip(), (diagram_path, tag)


def assert_arrowheads_clear_of_cards(svg):
    # These diagrams use a shared coordinate system for the cards and arrows.
    assert not svg.findall(".//*[@transform]")
    heads = [head for head in svg.findall(f"{SVG_NAMESPACE}polygon")
             if head.get("class") in {"arrowhead", "update-head"}]
    cards = svg.findall(f"{SVG_NAMESPACE}rect[@x][@y]")
    assert heads and cards
    for head in heads:
        vertices = [tuple(map(float, point.split(","))) for point in head.attrib["points"].split()]
        for card in cards:
            x, y, width, height = (float(card.attrib[k]) for k in ("x", "y", "width", "height"))
            assert not any(x < px < x + width and y < py < y + height for px, py in vertices)
    return heads


@pytest.mark.parametrize("filename", ("readme-thought-transfer.svg", "readme-practice-path.svg"))
def test_readme_arrowheads_stay_outside_diagram_cards(filename):
    assert_arrowheads_clear_of_cards(ElementTree.parse(DIAGRAM_DIR / filename).getroot())


def test_system_design_workflow_has_visible_labelled_arrows_and_a_source_link():
    filename = "ch06-workflow-evidence-handoff.svg"
    svg = ElementTree.parse(DIAGRAM_DIR / filename).getroot()
    heads = assert_arrowheads_clear_of_cards(svg)
    paths = svg.findall(f"{SVG_NAMESPACE}path[@class='flow']")
    labels = svg.findall(f"{SVG_NAMESPACE}text[@class='edge-label']")
    assert len(heads) == len(paths) == len(labels) == 5
    lesson = (ROOT / "docs/06_llm_applications/05_system_design.md").read_text(encoding="utf-8")
    assert re.search(rf"(?<!!)\[[^\]\n]+\]\(\.\./public/diagrams/{re.escape(filename)}\)", lesson)


@pytest.mark.parametrize("filename", (
    "tutorial-concept-connections.svg",
    "ch07-alignment-correspondences.svg",
    "ch05-llm-prediction-generation.svg",
    "ch07-text-to-multimodal.svg",
    "ch07-visual-language-interface.svg",
))
def test_concept_edges_have_labels_and_clear_arrowheads(filename):
    svg = ElementTree.parse(DIAGRAM_DIR / filename).getroot()
    heads = assert_arrowheads_clear_of_cards(svg)
    paths = [p for p in svg.findall(f"{SVG_NAMESPACE}path")
             if p.get("class") in {"arrow", "analogy", "update"}]
    labels = svg.findall(f"{SVG_NAMESPACE}text[@class='edge-label']")
    assert len(paths) == len(heads) == len(labels)
    assert all("".join(label.itertext()).strip() for label in labels)
    if filename == "tutorial-concept-connections.svg":
        assert all(path.get("class") == "analogy" for path in paths)
    if filename == "ch05-llm-prediction-generation.svg":
        assert sum(path.get("class") == "update" for path in paths) == 1
        assert sum(head.get("class") == "update-head" for head in heads) == 1


def test_tutorial_roadmap_uses_explicit_visible_arrowheads():
    """Keep both learning branches and their arrowheads visible."""
    for filename in ("tutorial-roadmap.svg", "tutorial-roadmap-mobile.svg"):
        root = ElementTree.parse(DIAGRAM_DIR / filename).getroot()
        arrow_paths = root.findall(f".//{SVG_NAMESPACE}path[@class='arrow']")
        arrowheads = root.findall(
            f".//{SVG_NAMESPACE}polygon[@class='arrowhead']"
        )
        feedback_heads = root.findall(
            f".//{SVG_NAMESPACE}polygon[@class='feedback-head']"
        )

        assert len(arrow_paths) == len(arrowheads) == 8, filename
        assert len(feedback_heads) == 1, filename
        route_ids = {
            group.get("id") for group in root.findall(f".//{SVG_NAMESPACE}g")
            if (group.get("id") or "").startswith("route-")
        }
        assert route_ids == {"route-5-to-6", "route-5-to-7", "route-6-to-8", "route-7-to-8"}
        for route in route_ids:
            group = root.find(f".//{SVG_NAMESPACE}g[@id='{route}']")
            assert group.find(f"{SVG_NAMESPACE}path[@class='arrow']") is not None
            assert group.find(f"{SVG_NAMESPACE}polygon[@class='arrowhead']") is not None
