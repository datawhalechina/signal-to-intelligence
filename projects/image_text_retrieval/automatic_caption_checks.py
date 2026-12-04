"""Automatic signals for saved captions, not factual correctness judgments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from .coco import sha256_file
from .generation_budget import REFERENCE, summarize
from .real_retrieval import ClipEncoder


def text_flags(text, ids, eos, cap=32):
    words = re.findall(r"\w+", text.lower())
    triples = Counter(tuple(words[i:i+3]) for i in range(len(words)-2))
    return dict(empty=not text.strip(), output_tokens=len(ids),
        ends_with_eos=bool(ids) and ids[-1] in eos,
        limit_without_eos=len(ids) == cap and ids[-1] not in eos,
        repeated_trigrams=[" ".join(k) for k, n in triples.items() if n > 1])


def build_checks(report):
    eos = report["common"]["generation_config"]["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    conditions = []
    for entry in report["conditions"]:
        summary = summarize(entry["calls"])
        if summary != entry["summary"] or not all(summary["stable_by_image"].values()):
            raise ValueError("report mismatch or unstable output; do not select one repeat")
        rows = []
        for d in entry["diagnostics"]:
            repeated = [c for c in entry["calls"] if c["image_id"] == d["image_id"]]
            if any(c["token_ids"] != d["token_ids"] or c["text"] != d["text"] for c in repeated):
                raise ValueError("diagnostic differs from timed outputs")
            rows.append(dict(image_id=d["image_id"], text=d["text"],
                **text_flags(d["text"], d["token_ids"], eos)))
        conditions.append(dict(budget=entry["budget"], independent_images=10, rows=rows,
            empty_count=sum(x["empty"] for x in rows),
            cap_count=sum(x["limit_without_eos"] for x in rows),
            repetition_flag_count=sum(bool(x["repeated_trigrams"]) for x in rows),
            stable_images=sum(summary["stable_by_image"].values())))
    return dict(data_kind="automatic_caption_signals", conditions=conditions,
        factual_review_status="not_reviewed",
        scope="end markers, limits and lexical repetition are mechanical signals, not factual accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REFERENCE)
    parser.add_argument("--run-clip", action="store_true")
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("new output directory required")
    result = build_checks(json.loads(args.report.read_text()))
    result["source_report_sha256"] = sha256_file(args.report)
    result["implementation_sha256"] = sha256_file(Path(__file__))
    if args.run_clip:
        if args.packet is None:
            parser.error("--packet required for verified resized PNG views")
        keypath = args.packet/"private_key.json"
        key = json.loads(keypath.read_text())
        if key["report_sha256"] != result["source_report_sha256"]:
            raise ValueError("packet source mismatch")
        views = {(x["budget"], x["image_id"]):x for x in key["cases"]}
        paths, texts, rows = [], [], []
        for condition in result["conditions"]:
            for row in condition["rows"]:
                view = views[(condition["budget"], row["image_id"])]
                path = args.packet/"review/images"/(view["case_id"]+".png")
                if sha256_file(path) != view["png_sha256"]:
                    raise ValueError("review PNG mismatch")
                paths.append(path)
                texts.append("A photo depicts " + row["text"])
                rows.append(row)
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        encoder = ClipEncoder()
        image, text, _ = encoder.encode(paths, texts, batch_size=1)
        cosine = (image*text).sum(1)/(np.linalg.norm(image, axis=1)*np.linalg.norm(text, axis=1))
        for row, value in zip(rows, cosine):
            row["clip_cosine"] = float(value)
            row["clipscore_style"] = 2.5*max(0., float(value))
        for condition in result["conditions"]:
            condition["mean_clipscore_style"] = float(np.mean([x["clipscore_style"] for x in condition["rows"]]))
        result["clip"] = dict(metadata=encoder.metadata, prefix="A photo depicts ", weight=2.5,
            packet_sha256=sha256_file(keypath),
            image_processing="cached resized review view is resized/cropped again to CLIP224",
            scope="CLIPScore-style HF CPU implementation; not official bitwise reproduction or factual score")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps([{k:v for k,v in c.items() if k != "rows"} for c in result["conditions"]], indent=2))


if __name__ == "__main__":
    main()
