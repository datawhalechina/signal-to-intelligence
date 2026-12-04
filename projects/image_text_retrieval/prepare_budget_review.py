"""Prepare unscored, budget-masked review views; never run model weights."""
import argparse
from html import escape
import importlib.metadata
import json
from pathlib import Path
import random

import numpy as np

from .coco import load_manifest, sha256_file
from .generation_budget import REFERENCE, BUDGETS, summarize
from .generation_interface import ROOT, REVISION, MANIFEST_SHA


def unpack_pixels(values, grid, patch=14, merge=2, temporal=2):
    """Invert this checkpoint's slow image processor patch layout, not a model."""
    t, h, w = grid
    if t != 1 or h % merge or w % merge or values.shape != (t*h*w, 3*temporal*patch*patch):
        raise ValueError("single-image patch layout required")
    frames = values.reshape(t, h//merge, w//merge, merge, merge, 3, temporal, patch, patch)
    frames = frames.transpose(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t*temporal, 3, h*patch, w*patch)
    if not np.array_equal(frames[0], frames[1]):
        raise ValueError("static image temporal copies differ")
    return frames[0]


def render(cases):
    sections = []
    for c in cases:
        marker = "达到新增token上限且无结束标记" if c["limit_without_eos"] else "包含结束标记或未达到上限"
        sections.append(f'<section><h2>{escape(c["case_id"])}</h2>'
            f'<img src="{escape(c["image"], quote=True)}" alt="当前实际缩放输入视图">'
            f'<p>{escape(c["text"])}</p><p>停止记录：{marker}</p></section>')
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>生成输出事实复核</title><style>body{font-family:sans-serif;max-width:850px;'
        'margin:auto;padding:20px;line-height:1.7}section{border-top:1px solid #aaa;padding:20px 0}'
        'img{max-width:100%;height:auto}p{overflow-wrap:anywhere}</style>'
        '<h1>生成输出事实复核</h1><p>先在responses.json记录审阅者、日期、已接触材料及任务要求。'
        '根据每个当前视图拆分对象、属性、动作和关系，填写支持、矛盾或无法核实及依据。'
        '遗漏、句子完整性和重复单独记录；原句不修改，不补完截断内容。</p>'
        '<p>顺序已打乱，仅隐藏预算标签，清晰度与尺寸仍可能提示档位，不能称为完全盲评。'
        '不要用其他清晰视图或原图记忆补足当前证据。仅打开review目录，不读取私有映射。'
        '准备材料不等于完成复核。</p>' + ''.join(sections) + '</html>')


def prepare(args):
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    report = json.loads(args.report.read_text())
    common = report["common"]
    if args.snapshot.name != REVISION or sha256_file(args.manifest) != MANIFEST_SHA:
        raise ValueError("fixed snapshot and gallery required")
    if common["revision"] != REVISION or common["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("report identity mismatch")
    if importlib.metadata.version("transformers") != common["environment"]["transformers"]:
        raise ValueError("use recorded processor version")
    for name, digest in common["file_sha256"].items():
        if not name.endswith(".safetensors") and sha256_file(args.snapshot/name) != digest:
            raise ValueError("processor/config bytes mismatch: " + name)
    manifest, paths, _, _ = load_manifest(args.manifest, args.images_dir)
    sources = {item["id"]:(item, path) for item, path in zip(manifest["images"][:10], paths[:10])}
    if [entry["budget"] for entry in report["conditions"]] != list(BUDGETS):
        raise ValueError("all three budgets required")
    from PIL import Image
    from transformers import AutoProcessor

    rows = []
    for entry in report["conditions"]:
        summary = summarize(entry["calls"])
        if summary != entry["summary"] or not all(summary["stable_by_image"].values()):
            raise ValueError("unstable or inconsistent outputs; do not pick a good repeat")
        if {d["image_id"] for d in entry["diagnostics"]} != set(sources):
            raise ValueError("expected all ten fixed images")
        processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True,
            use_fast=False, min_pixels=entry["budget"]*28*28, max_pixels=entry["budget"]*28*28)
        for d in entry["diagnostics"]:
            item, path = sources[d["image_id"]]
            if item["sha256"] != d["image_sha256"]:
                raise ValueError("diagnostic image mismatch")
            calls = [c for c in entry["calls"] if c["image_id"] == d["image_id"]]
            if any(c["text"] != d["text"] or c["token_ids"] != d["token_ids"] for c in calls):
                raise ValueError("diagnostic and measured output differ")
            with Image.open(path) as source:
                batch = processor.image_processor(images=[source.convert("RGB")], return_tensors="np")
            grid = batch["image_grid_thw"][0].tolist()
            if grid != d["grid"]:
                raise ValueError("reconstructed processor grid mismatch")
            pixels = unpack_pixels(batch["pixel_values"], grid)
            mean = np.array(processor.image_processor.image_mean).reshape(3, 1, 1)
            std = np.array(processor.image_processor.image_std).reshape(3, 1, 1)
            rgb = np.clip(np.rint((pixels*std+mean)/processor.image_processor.rescale_factor), 0, 255)
            view = Image.fromarray(rgb.astype(np.uint8).transpose(1, 2, 0), "RGB")
            again = processor.image_processor(images=[view], do_resize=False, return_tensors="np")
            if not np.array_equal(again["pixel_values"], batch["pixel_values"]):
                raise ValueError("display view does not reproduce normalized processor tensor")
            eos = common["generation_config"]["eos_token_id"]
            eos = eos if isinstance(eos, list) else [eos]
            cap = len(d["token_ids"]) == common["decode"]["max_new_tokens"] and d["token_ids"][-1] not in eos
            rows.append(dict(budget=entry["budget"], diagnostic=d, view=view, limit_without_eos=cap))
    random.Random(42).shuffle(rows)
    cases, mappings = [], []
    public = args.output_dir/"review"
    (public/"images").mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows, 1):
        identifier = f"case-{i:03d}"
        image = f"images/{identifier}.png"
        row["view"].save(public/image)
        cases.append(dict(case_id=identifier, image=image, text=row["diagnostic"]["text"],
            limit_without_eos=row["limit_without_eos"], review_status="pending",
            claims=[dict(text="", verdict=None, evidence="")], omissions=[],
            omissions_review_status="pending", completeness=None, repetition=None, notes=""))
        mappings.append(dict(case_id=identifier, budget=row["budget"], image_id=row["diagnostic"]["image_id"],
            grid=row["diagnostic"]["grid"], png_sha256=sha256_file(public/image),
            processor_roundtrip_exact=True))
    response = dict(review_status="pending", reviewer=None, reviewed_at=None, task_requirements="",
        prior_exposure="", verdict_options=["支持", "矛盾", "无法核实"], cases=cases)
    (public/"responses.json").write_text(json.dumps(response, ensure_ascii=False, indent=2)+"\n")
    (public/"review.html").write_text(render(cases))
    private = dict(seed=42, report_sha256=sha256_file(args.report), manifest_sha256=MANIFEST_SHA,
        implementation_sha256=sha256_file(Path(__file__)), review_status="pending", cases=mappings,
        scope="material preparation only; no human judgments")
    (args.output_dir/"private_key.json").write_text(json.dumps(private, ensure_ascii=False, indent=2)+"\n")
    print(f"Prepared {len(cases)} views; all roundtrips exact; all judgments pending. Share only {public}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REFERENCE)
    parser.add_argument("--manifest", type=Path, default=ROOT/"projects/image_text_retrieval/outputs/coco_manifest.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT/"data/external/coco/val2017")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
