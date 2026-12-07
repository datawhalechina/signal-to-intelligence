"""Execute the RAG lesson's reciprocal rank fusion example."""
from copy import deepcopy
from pathlib import Path
import re

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.fixture
def fuse():
    path = DOCS / "06_llm_applications/extensions/rag_advanced.md"
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), "exec"), scope)
    return scope["fuse_ranks"]


def test_rank_fusion_missing_candidates_and_input_preservation(fuse):
    rankings = [["A", "B"], ["B", "C"]]
    before = deepcopy(rankings)
    ranked, scores = fuse(rankings)
    assert ranked == ["B", "A", "C"]
    assert scores["B"] == pytest.approx(1/62 + 1/61)
    assert scores["A"] == pytest.approx(1/61)
    assert scores["C"] == pytest.approx(1/62)
    assert rankings == before


def test_ties_empty_inputs_and_one_based_rank(fuse):
    assert fuse([]) == ([], {})
    assert fuse([[], []]) == ([], {})
    ranked, scores = fuse([["B"], ["A"]], c=1)
    assert ranked == ["A", "B"]
    assert scores == {"B": 0.5, "A": 0.5}


@pytest.mark.parametrize("c", [True, 0, -1, float("inf"), float("nan"), "60"])
def test_invalid_fusion_parameters(fuse, c):
    with pytest.raises(ValueError):
        fuse([["A"]], c=c)


@pytest.mark.parametrize("ranking", [["A", "A"], [""], [1]])
def test_invalid_document_ids(fuse, ranking):
    with pytest.raises(ValueError):
        fuse([ranking])
