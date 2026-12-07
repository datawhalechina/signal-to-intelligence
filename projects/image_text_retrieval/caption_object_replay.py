"""Check lexical cues for COCO object categories in already-saved captions."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile


REFERENCE = Path(__file__).with_name("automatic_caption_results.json")
INSTANCES_MEMBER = "annotations/instances_val2017.json"
ALIASES = {
    "person": (
        "people", "man", "men", "woman", "women", "child", "children",
        "skier", "skiers", "player", "players", "umpire",
    ),
    "bear": ("bears",),
    "bed": ("beds",),
    "bowl": ("bowls",),
}


def object_targets(instances, image_ids):
    """Choose one largest non-crowd instance per image, breaking ties by annotation ID."""
    categories = {row["id"]: row["name"] for row in instances["categories"]}
    best = {}
    for row in instances["annotations"]:
        image_id = row["image_id"]
        if image_id not in image_ids or row["iscrowd"]:
            continue
        area = row["area"]
        if not math.isfinite(area) or area <= 0:
            continue
        choice = (area, -row["id"])
        if image_id not in best or choice > best[image_id][0]:
            best[image_id] = (choice, row)
    return {
        image_id: {
            "annotation_id": row["id"],
            "category": categories[row["category_id"]],
            "area": row["area"],
        }
        for image_id, (_, row) in best.items()
    }


def words(text):
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def lexical_cues(text, category):
    tokens = words(text)
    matches = []
    for term in (category, *ALIASES.get(category, ())):
        phrase = words(term)
        if any(tokens[i:i + len(phrase)] == phrase for i in range(len(tokens))):
            matches.append(term)
    return matches


def replay(saved, instances):
    if saved["data_kind"] != "automatic_caption_signals":
        raise ValueError("expected saved automatic caption checks")
    reports = {}
    expected = None
    for condition in saved["conditions"]:
        budget = condition["budget"]
        if budget in reports:
            raise ValueError("duplicate budget")
        ids = {row["image_id"] for row in condition["rows"]}
        if not ids or len(ids) != len(condition["rows"]) or (
            expected is not None and ids != expected
        ):
            raise ValueError("each budget must contain the same unique image IDs")
        expected = ids
        reports[budget] = condition["rows"]
    if not reports:
        raise ValueError("no saved conditions")

    targets = object_targets(instances, expected)
    conditions = []
    for budget, saved_rows in sorted(reports.items()):
        rows = []
        for saved_row in sorted(saved_rows, key=lambda row: row["image_id"]):
            image_id, text = saved_row["image_id"], saved_row["text"]
            target = targets.get(image_id)
            cap_flag = saved_row["limit_without_eos"]
            cues = lexical_cues(text, target["category"]) if target else []
            if not text.strip():
                status = "no_output"
            elif target is None:
                status = "no_target_annotation"
            else:
                status = "lexical_candidate" if cues else "unresolved_no_phrase"
            rows.append(dict(
                image_id=image_id, caption=text, target=target, matched_phrases=cues,
                status=status, limit_without_eos=cap_flag, factual_status="not_reviewed",
            ))
        conditions.append(dict(
            budget=budget, rows=rows, counts=dict(Counter(row["status"] for row in rows)),
            candidates_with_limit_flag=sum(
                row["status"] == "lexical_candidate" and row["limit_without_eos"] for row in rows
            ),
        ))
    return dict(
        data_kind="historical_caption_object_replay",
        image_count=len(expected),
        independent_evaluation=False,
        factual_review_status="not_reviewed",
        scope="Lexical cues only; no phrase match is unresolved, not a verified omission.",
        conditions=conditions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-zip", type=Path, required=True)
    parser.add_argument("--saved-checks", type=Path, default=REFERENCE)
    parser.add_argument("--report", type=Path, required=True, help="New JSON file; never overwritten")
    args = parser.parse_args()
    saved_bytes = args.saved_checks.read_bytes()
    with ZipFile(args.annotations_zip) as archive:
        annotation_bytes = archive.read(INSTANCES_MEMBER)
    report = replay(json.loads(saved_bytes), json.loads(annotation_bytes))
    report.update(
        source_checks_sha256=hashlib.sha256(saved_bytes).hexdigest(),
        instances_sha256=hashlib.sha256(annotation_bytes).hexdigest(),
        instances_member=INSTANCES_MEMBER,
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps([{"budget": row["budget"], **row["counts"]} for row in report["conditions"]]))


if __name__ == "__main__":
    main()
