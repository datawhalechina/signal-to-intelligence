"""Prepare a local blinded worksheet from verified, existing caption reports."""

import argparse
from html import escape
import json
from pathlib import Path
import random

from .coco import sha256_file
from .workstation_benchmark import compare_reports, prepare_workload


def build_cases(comparison, workload, limit=3, seed=42):
    """Select the first IDs, show degraded views first, and leave judgments blank."""
    views = {(row["image_id"], row["condition"]): row for row in workload}
    pairs = {(row["image_id"], row["condition"]): row for row in comparison["inputs"]}
    if len(views) != len(workload) or len(pairs) != len(comparison["inputs"]) or set(views) != set(pairs):
        raise ValueError("report inputs and verified image views must match exactly")
    ids = sorted({key[0] for key in views})
    if set(views) != {(identifier, condition) for identifier in ids
                      for condition in ("original", "low_detail")}:
        raise ValueError("both original and low-detail views required for every image")
    if type(limit) is not int or not 1 <= limit <= len(ids):
        raise ValueError("limit must select nonempty first image IDs")
    cases, key = [], []
    rng = random.Random(seed)
    for condition in ("low_detail", "original"):
        for identifier in ids[:limit]:
            pair = pairs[(identifier, condition)]
            if not pair["baseline_stable"] or not pair["candidate_stable"]:
                raise ValueError("repeat outputs differ; do not silently select one caption")
            predictions = [("float32", pair["baseline_caption"]),
                           ("dynamic-int8", pair["candidate_caption"])]
            rng.shuffle(predictions)
            case_id = f"{identifier:012d}-{condition}"
            cases.append(dict(case_id=case_id, image_id=identifier, condition=condition,
                image=f"images/{case_id}.png", review_status="pending",
                captions=[dict(label=label, text=prediction[1],
                    claims=[dict(text="", verdict=None, evidence="")], omissions=[], notes="")
                    for label, prediction in zip(("A", "B"), predictions)]))
            key.append(dict(case_id=case_id, labels={label: prediction[0]
                       for label, prediction in zip(("A", "B"), predictions)}))
    return cases, key, views


def render_review(cases):
    sections = []
    for case in cases:
        captions = "".join(f'<h3>{escape(row["label"])}</h3><p>{escape(row["text"])}</p>'
                           for row in case["captions"])
        sections.append(f'<section><h2>{escape(case["case_id"])}</h2>'
            f'<img src="{escape(case["image"], quote=True)}" alt="待复核的当前输入视图">'
            f'{captions}</section>')
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>图像描述独立复核</title><style>'
        'body{font-family:sans-serif;max-width:850px;margin:auto;padding:24px;line-height:1.7}'
        'section{border-top:1px solid #aaa;margin-top:32px;padding-top:16px}'
        'img{max-width:100%;height:auto}h3{margin-bottom:0}p{overflow-wrap:anywhere}'
        '</style><h1>图像描述独立复核</h1>'
        '<p>逐条根据当前视图核对 A/B 描述，将对象、属性、动作与关系拆成事实。'
        '记录“支持”“矛盾”或“无法核实”及图像依据，另记任务相关遗漏。'
        '图片中看不清的内容不能凭原图记忆或另一条描述补足。</p>'
        '<p>先完成全部低细节视图，再看原图。请在 responses.json 填写审阅者、日期、'
        '逐条判断与依据；不要读取私有映射或其他人的检查意见。'
        'A/B 仅隐藏精度配置，不代表样本随机抽样或已经完成独立评价。</p>'
        + "".join(sections) + '</html>')


def write_packet(output_dir, cases, key, views, provenance, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    public = output_dir / "review"
    (public / "images").mkdir(parents=True)
    images = []
    for case in cases:
        view = views[(case["image_id"], case["condition"])]
        path = public / case["image"]
        view["image"].save(path)
        images.append(dict(case_id=case["case_id"], png_sha256=sha256_file(path),
                           pixel_sha256=view["expected"]["pixel_sha256"]))
    response = dict(schema_version=1, review_status="pending", reviewer=None,
        reviewed_at=None, verdict_options=["支持", "矛盾", "无法核实"], cases=cases)
    files = {public / "responses.json": response,
        output_dir / "private_key.json": dict(seed=seed, provenance=provenance,
            images=images, cases=key, review_status="pending",
            scope="worksheet preparation only; no quality score or adoption decision")}
    for path, payload in files.items():
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    with (public / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(render_review(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "images-dir", "reference-report", "fp32-report", "int8-report", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    baseline = json.loads(args.fp32_report.read_text())
    candidate = json.loads(args.int8_report.read_text())
    identities = dict(manifest_sha256=sha256_file(args.manifest),
                      reference_report_sha256=sha256_file(args.reference_report))
    for name, digest in identities.items():
        if baseline[name] != digest or candidate[name] != digest:
            raise ValueError("source identity mismatch: " + name)
    comparison = compare_reports(baseline, candidate)
    workload = prepare_workload(args.manifest, args.images_dir, args.reference_report)
    cases, key, views = build_cases(comparison, workload, args.limit, args.seed)
    provenance = dict(**identities, fp32_report_sha256=sha256_file(args.fp32_report),
                      int8_report_sha256=sha256_file(args.int8_report),
                      selection="first image IDs from fixed generation reference; low detail first",
                      model=baseline["model"])
    write_packet(args.output_dir, cases, key, views, provenance, args.seed)
    print(f"Prepared {len(cases)} views / {2*len(cases)} captions; all judgments pending.")
    print("Give reviewers only:", args.output_dir / "review")
    print("Keep private:", args.output_dir / "private_key.json")


if __name__ == "__main__":
    main()
