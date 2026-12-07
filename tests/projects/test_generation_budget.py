"""Offline regression checks for the fixed generation-budget protocol."""
from copy import deepcopy
import json
from pathlib import Path
import re

import pytest

from projects.image_text_retrieval.generation_budget import summarize, BUDGETS
from projects.image_text_retrieval.generation_interface import check_interface


def calls():
    return [dict(image_id=i, repeat=r, seconds=1.+r, token_ids=[i, 2], text=str(i))
            for r in range(3) for i in range(10)]


def test_summary_does_not_count_repeats_as_independent_images():
    result = summarize(calls())
    assert result["calls"] == 30 and result["independent_images"] == 10
    assert result["median_seconds"] == 2.
    assert all(result["stable_by_image"].values())
    rows = calls()
    rows[-1]["token_ids"] = [999]
    assert summarize(rows)["stable_by_image"]["9"] is False


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nan", "zero"])
def test_invalid_repeat_or_timing_rejected(bad):
    rows = deepcopy(calls())
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1] = rows[9].copy()
    else:
        rows[0]["seconds"] = float("nan") if bad == "nan" else 0
    with pytest.raises(ValueError):
        summarize(rows)


def test_protocol_is_explicit_and_does_not_choose_budget():
    root = Path(__file__).resolve().parents[2]
    text = (root / "projects/image_text_retrieval/GENERATION_BUDGET.md").read_text()
    assert BUDGETS == (64, 256, 1024)
    for phrase in ("独立新进程", "移除hook", "不测TTFT", "三档", "不降精度"):
        assert phrase in text


def test_archived_three_budget_measurements_are_recomputable():
    root = Path(__file__).resolve().parents[2]
    project = root / "projects/image_text_retrieval"
    report = json.loads((project / "generation_budget_results.json").read_text())
    guide = (project / "GENERATION_BUDGET_RESULTS.md").read_text()
    documented = set(re.findall(r"(?m)^\|\s*`([a-z_]+)`\s*\|", guide))
    required_fields = {"diagnostics", "memory"}
    assert required_fields <= documented
    assert [r["budget"] for r in report["conditions"]] == list(BUDGETS)
    ids = None
    for entry in report["conditions"]:
        assert required_fields <= entry.keys()
        assert summarize(entry["calls"]) == entry["summary"]
        current = [d["image_id"] for d in entry["diagnostics"]]
        assert len(current) == 10 and len(set(current)) == 10
        if ids is None:
            ids = current
        assert current == ids
        for d in entry["diagnostics"]:
            t, h, w = d["grid"]
            assert check_interface(d["grid"], 2, t*h*w,
                d["counts"]["language_visual_positions"], d["observed"]) == d["counts"]
            assert d["input_tokens"] == d["counts"]["language_visual_positions"] + 33
        assert entry["review_status"] == "not_reviewed"
        assert entry["source_report_sha256"]
