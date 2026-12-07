"""Historical wording cues cannot become omission or factual-accuracy labels."""

import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from projects.image_text_retrieval.caption_object_replay import INSTANCES_MEMBER, replay


def fixture():
    def saved_row(image_id, text, cap=False):
        return {"image_id": image_id, "text": text, "limit_without_eos": cap}

    return {
        "data_kind": "automatic_caption_signals",
        "conditions": [
            {"budget": 64, "rows": [
                saved_row(1, "A skier and an apple.", True),
                saved_row(2, "A bowl is near the bedspread."),
                saved_row(3, "A bird."),
                saved_row(4, " "),
            ]},
            {"budget": 256, "rows": [
                saved_row(1, "A child stands in the snow."),
                saved_row(2, "There is no bed."),
                saved_row(3, "A bird."),
                saved_row(4, "A person."),
            ]},
        ],
    }, {
        "categories": [
            {"id": 1, "name": "person"}, {"id": 2, "name": "bed"}, {"id": 3, "name": "bowl"},
        ],
        "annotations": [
            {"image_id": 1, "id": 11, "category_id": 2, "area": 999, "iscrowd": 1},
            {"image_id": 1, "id": 10, "category_id": 1, "area": 50, "iscrowd": 0},
            {"image_id": 2, "id": 21, "category_id": 3, "area": 40, "iscrowd": 0},
            {"image_id": 2, "id": 20, "category_id": 2, "area": 40, "iscrowd": 0},
            {"image_id": 4, "id": 40, "category_id": 1, "area": 30, "iscrowd": 0},
        ],
    }


def test_replay_keeps_surface_match_terminator_and_fact_state_separate():
    saved, instances = fixture()
    report = replay(saved, instances)
    low, high = report["conditions"]
    assert not report["independent_evaluation"] and report["image_count"] == 4
    assert [row["status"] for row in low["rows"]] == [
        "lexical_candidate", "unresolved_no_phrase", "no_target_annotation", "no_output",
    ]
    assert low["rows"][0]["matched_phrases"] == ["skier"]
    assert low["candidates_with_limit_flag"] == 1
    assert low["rows"][1]["target"]["annotation_id"] == 20
    # Even a negated mention is only a lexical candidate, never a verified fact.
    assert high["rows"][1]["status"] == "lexical_candidate"
    assert all(row["factual_status"] == "not_reviewed"
               for condition in report["conditions"] for row in condition["rows"])


def test_replay_refuses_partial_pairs():
    saved, instances = fixture()
    saved["conditions"][1]["rows"].pop()
    with pytest.raises(ValueError, match="same unique image IDs"):
        replay(saved, instances)


def test_cli_reads_local_archive_without_extracting_or_overwriting(tmp_path):
    saved, instances = fixture()
    source, archive, report = [tmp_path / name for name in ("saved.json", "annot.zip", "report.json")]
    source.write_text(json.dumps(saved))
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(INSTANCES_MEMBER, json.dumps(instances))
    root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable, "-m", "projects.image_text_retrieval.caption_object_replay",
        "--saved-checks", str(source), "--annotations-zip", str(archive), "--report", str(report),
    ]
    subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
    recorded = report.read_bytes()
    assert len(json.loads(recorded)["instances_sha256"]) == 64
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert result.returncode != 0 and "FileExistsError" in result.stderr
    assert report.read_bytes() == recorded
    assert not (tmp_path / "annotations").exists()
