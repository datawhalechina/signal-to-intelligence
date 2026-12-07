"""Mechanical caption checks are not human or factual judgments."""
import json
from pathlib import Path

from projects.image_text_retrieval.automatic_caption_checks import text_flags, build_checks

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "projects/image_text_retrieval"


def test_stop_and_lexical_flags_are_separate():
    assert text_flags("", [], [2])["empty"]
    assert not text_flags("A bear.", [1, 2], [2], cap=2)["limit_without_eos"]
    assert text_flags("A bear", [1, 3], [2], cap=2)["limit_without_eos"]
    assert text_flags("a player in a field and a player in a shirt", [1], [2])["repeated_trigrams"]


def test_saved_signals_recompute_and_do_not_claim_factual_accuracy():
    raw = json.loads((PROJECT/"generation_budget_results.json").read_text())
    saved = json.loads((PROJECT/"automatic_caption_results.json").read_text())
    computed = build_checks(raw)
    for a, b in zip(computed["conditions"], saved["conditions"]):
        assert all(a[k] == b[k] for k in a if k != "rows")
        for row, stored in zip(a["rows"], b["rows"]):
            assert all(stored[k] == v for k,v in row.items())
            assert abs(stored["clipscore_style"] - 2.5*max(stored["clip_cosine"], 0)) < 1e-12
    assert saved["factual_review_status"] == "not_reviewed"
    assert saved["clip"]["prefix"] == "A photo depicts "
