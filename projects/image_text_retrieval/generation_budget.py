"""Frozen three-budget Qwen generation comparison; default is saved-report replay."""
import argparse
import gc
import json
from pathlib import Path
import platform
import time

import numpy as np

from .coco import load_manifest, sha256_file
from .generation_interface import ROOT, REVISION, MODEL_ID, PROMPT, MANIFEST_SHA, check_interface, memory

BUDGETS = (64, 256, 1024)
REFERENCE = Path(__file__).with_name("generation_budget_results.json")
DECODE = dict(do_sample=False, num_beams=1, max_new_tokens=32, use_cache=True)


def summarize(rows):
    if len(rows) != 30 or len({r["image_id"] for r in rows}) != 10:
        raise ValueError("three repeats of ten images required")
    times = np.asarray([r["seconds"] for r in rows])
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("positive finite timings required")
    stable = {}
    for identifier in sorted({r["image_id"] for r in rows}):
        matches = [r for r in rows if r["image_id"] == identifier]
        if len(matches) != 3 or {r["repeat"] for r in matches} != {0, 1, 2}:
            raise ValueError("missing or duplicate image/repeat")
        stable[str(identifier)] = all(r["token_ids"] == matches[0]["token_ids"]
                                     and r["text"] == matches[0]["text"] for r in matches)
    return dict(calls=30, independent_images=10, median_seconds=float(np.median(times)),
                p95_seconds=float(np.percentile(times, 95)), stable_by_image=stable)


def inspect(model, inputs, torch):
    mask = inputs["input_ids"].eq(model.config.image_token_id)
    observed, values = {}, []

    def merger(module, args, output):
        observed.update(merger_input_shape=list(args[0].shape), merger_output_shape=list(output.shape))

    def visual(module, args, output):
        observed["visual_output_shape"] = list(output.shape)
        values.append(output.detach().clone())

    def language(module, args, kwargs):
        if "language_input_shape" not in observed:
            embedded = kwargs["inputs_embeds"]
            observed.update(language_input_shape=list(embedded.shape),
                language_visual_shape=list(embedded[mask].shape),
                language_visual_exact_match=torch.equal(embedded[mask], values[0]))

    hooks = [model.model.visual.merger.register_forward_hook(merger),
             model.model.visual.register_forward_hook(visual),
             model.model.language_model.register_forward_pre_hook(language, with_kwargs=True)]
    try:
        with torch.inference_mode():
            tokens = model.generate(**inputs, **DECODE)
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    counts = check_interface(inputs["image_grid_thw"][0].tolist(),
        model.config.vision_config.spatial_merge_size, int(inputs["pixel_values"].shape[0]),
        int(mask.sum().item()), observed)
    return counts, observed, tokens


def run(args):
    if args.output_dir.exists():
        raise FileExistsError("new output directory required")
    if args.snapshot.name != REVISION or sha256_file(args.manifest) != MANIFEST_SHA:
        raise ValueError("fixed revision and gallery required")
    manifest, paths, _, _ = load_manifest(args.manifest, args.images_dir)
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    identities = {p.name:sha256_file(p) for p in sorted(args.snapshot.iterdir()) if p.is_file()}
    baseline = json.loads(Path(__file__).with_name("generation_interface_results.json").read_text())
    if identities != baseline["file_sha256"]:
        raise ValueError("cached model bytes differ from verified single-image baseline")
    processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True,
        use_fast=False, min_pixels=args.budget*28*28, max_pixels=args.budget*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(args.snapshot),
        local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda").eval()
    phases = dict(loaded=memory(torch))
    workload, diagnostics = [], []
    messages = [{"role":"user", "content":[{"type":"image"}, {"type":"text", "text":PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for item, path in zip(manifest["images"][:10], paths[:10]):
        with Image.open(path) as source:
            inputs = processor(text=[text], images=[source.convert("RGB")], return_tensors="pt").to("cuda")
        workload.append((item["id"], inputs))
        counts, observed, tokens = inspect(model, inputs, torch)
        generated = tokens[0, inputs["input_ids"].shape[1]:].cpu().tolist()
        diagnostics.append(dict(image_id=item["id"], image_sha256=item["sha256"], counts=counts,
            observed=observed, grid=inputs["image_grid_thw"][0].tolist(),
            input_tokens=int(inputs["input_ids"].shape[1]), token_ids=generated,
            text=processor.tokenizer.decode(generated, skip_special_tokens=True)))
    del tokens
    gc.collect()
    with torch.inference_mode():
        for _ in range(2):
            warm = model.generate(**workload[0][1], **DECODE)
    del warm
    torch.cuda.synchronize()
    phases["warm"] = memory(torch)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for repeat in range(3):
        for identifier, inputs in workload:
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                tokens = model.generate(**inputs, **DECODE)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            generated = tokens[0, inputs["input_ids"].shape[1]:].cpu().tolist()
            rows.append(dict(image_id=identifier, repeat=repeat, seconds=seconds,
                token_ids=generated, output_tokens=len(generated),
                text=processor.tokenizer.decode(generated, skip_special_tokens=True)))
            del tokens
    phases["measured"] = memory(torch)
    report = dict(data_kind="measured_qwen_generation_budget", budget=args.budget,
        model_id=MODEL_ID, revision=REVISION, file_sha256=identities, manifest_sha256=MANIFEST_SHA,
        prompt=PROMPT, decode=DECODE, generation_config=model.generation_config.to_dict(),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
            transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
            dtype="bfloat16", attention="sdpa", threads=2),
        implementation_sha256=sha256_file(Path(__file__)),
        interface_implementation_sha256=sha256_file(Path(__file__).with_name("generation_interface.py")),
        protocol_sha256=sha256_file(Path(__file__).with_name("GENERATION_BUDGET.md")),
        diagnostics=diagnostics, calls=rows, summary=summarize(rows), memory=phases,
        review_status="not_reviewed", scope="fixed ten images; GPU-resident generate timing; no TTFT or adoption decision")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report["summary"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT/"projects/image_text_retrieval/outputs/coco_manifest.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT/"data/external/coco/val2017")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.run_model:
        if not REFERENCE.exists():
            print("No saved results yet; no default download or inference.")
            return
        report = json.loads(REFERENCE.read_text())
        for entry in report["conditions"]:
            print(entry["budget"], summarize(entry["calls"]))
        return
    if args.budget is None or args.snapshot is None or args.output_dir is None:
        parser.error("budget, snapshot and new output-dir required")
    run(args)


if __name__ == "__main__":
    main()
