"""Inspect one frozen Qwen2.5-VL image-to-language interface; not a benchmark."""
import argparse
import json
from pathlib import Path
import platform
import time

from .coco import load_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[2]
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PROMPT = "Describe the visible objects and their spatial relationships in one sentence."
MANIFEST_SHA = "c2ec67e58e413dc78dad1d11d8fde32f4ab0d580b139d8e350ff90239fd6d028"


def check_interface(grid, merge_size, pixel_rows, placeholders, observed):
    """Check actual processor, merger, vision output and language input together."""
    if len(grid) != 3 or any(type(x) is not int or x < 1 for x in grid):
        raise ValueError("positive integer THW grid required")
    if type(merge_size) is not int or merge_size < 1:
        raise ValueError("positive integer spatial merge required")
    t, h, w = grid
    if h % merge_size or w % merge_size:
        raise ValueError("grid not divisible by spatial merge")
    patches = t * h * w
    merged = patches // merge_size**2
    if pixel_rows != patches or placeholders != merged:
        raise ValueError("processor rows or language placeholders mismatch")
    if (observed["merger_input_shape"][0] != patches
            or observed["merger_output_shape"][0] != merged
            or observed["visual_output_shape"][0] != merged
            or observed["language_visual_shape"] != observed["visual_output_shape"]
            or not observed["language_visual_exact_match"]):
        raise ValueError("actual interface hook mismatch")
    return dict(encoder_positions=patches, language_visual_positions=merged)


def memory(torch):
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value, _ = line.split()
            values[key.rstrip(":") + "_bytes"] = int(value) * 1024
    values.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                  cuda_reserved_bytes=torch.cuda.memory_reserved(),
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return values


def run_processor(args):
    """Measure only the real processor, with no weights or model forward."""
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    if args.snapshot.name != REVISION or sha256_file(args.manifest) != MANIFEST_SHA:
        raise ValueError("fixed model revision and gallery required")
    manifest, paths, _, _ = load_manifest(args.manifest, args.images_dir)
    if manifest["images"][0]["id"] != 285:
        raise ValueError("fixed first image required")
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, AutoConfig

    config = AutoConfig.from_pretrained(str(args.snapshot), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True,
        use_fast=False, min_pixels=256*28*28, max_pixels=256*28*28)
    with Image.open(paths[0]) as source:
        image = source.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    grid = inputs["image_grid_thw"][0].tolist()
    patches = int(inputs["pixel_values"].shape[0])
    merge = config.vision_config.spatial_merge_size
    placeholders = int(inputs["input_ids"].eq(config.image_token_id).sum().item())
    if (patches != grid[0]*grid[1]*grid[2] or grid[1] % merge
            or grid[2] % merge or placeholders != patches // merge**2):
        raise ValueError("processor grid and placeholder count mismatch")
    report = dict(data_kind="measured_qwen_processor_only", model_id=MODEL_ID,
        revision=REVISION, manifest_sha256=MANIFEST_SHA, image_id=285,
        image_sha256=manifest["images"][0]["sha256"], input_image_size=list(image.size),
        prompt=PROMPT, pixel_budget=256*28*28, processor_use_fast=False,
        image_processor_config=processor.image_processor.to_dict(),
        image_grid_thw=grid, pixel_values_shape=list(inputs["pixel_values"].shape),
        spatial_merge_size=merge, image_placeholder_count=placeholders,
        input_token_count=int(inputs["input_ids"].shape[1]),
        processor_class=type(processor).__name__, image_processor_class=type(processor.image_processor).__name__,
        file_sha256={p.name:sha256_file(p) for p in sorted(args.snapshot.iterdir())
                     if p.is_file() and p.suffix in (".json", ".txt")},
        implementation_sha256=sha256_file(Path(__file__)),
        environment=dict(python=platform.python_version(), transformers=transformers.__version__),
        model_forward_executed=False,
        scope="real processor only; merger count calculated, no learned visual features or language forward checked")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run(args):
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    if args.snapshot.name != REVISION:
        raise ValueError("fixed snapshot revision required")
    if sha256_file(args.manifest) != MANIFEST_SHA:
        raise ValueError("frozen COCO gallery required")
    manifest, paths, _, _ = load_manifest(args.manifest, args.images_dir)
    if manifest["images"][0]["id"] != 285:
        raise ValueError("fixed first image required")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support required; no silent CPU fallback")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    files = sorted(p for p in args.snapshot.iterdir() if p.is_file())
    identities = {p.name: sha256_file(p) for p in files}
    processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True,
        use_fast=False, min_pixels=256*28*28, max_pixels=256*28*28)
    with Image.open(paths[0]) as source:
        image = source.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    grid = inputs["image_grid_thw"][0].tolist()
    pixel_rows = int(inputs["pixel_values"].shape[0])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(args.snapshot),
        local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda").eval()
    mask = inputs["input_ids"].eq(model.config.image_token_id).to("cuda")
    placeholders = int(mask.sum().item())
    inputs = inputs.to("cuda")
    observed, visual_values = {}, []

    def merger_hook(module, positional, result):
        observed["merger_input_shape"] = list(positional[0].shape)
        observed["merger_output_shape"] = list(result.shape)

    def visual_hook(module, positional, result):
        observed["visual_output_shape"] = list(result.shape)
        visual_values.append(result.detach().clone())

    def language_hook(module, positional, kwargs):
        if "language_input_shape" not in observed:
            embedded = kwargs["inputs_embeds"]
            selected = embedded[mask]
            observed["language_input_shape"] = list(embedded.shape)
            observed["language_visual_shape"] = list(selected.shape)
            observed["language_visual_exact_match"] = torch.equal(selected, visual_values[0])

    handles = [model.model.visual.merger.register_forward_hook(merger_hook),
        model.model.visual.register_forward_hook(visual_hook),
        model.model.language_model.register_forward_pre_hook(language_hook, with_kwargs=True)]
    torch.cuda.synchronize()
    before = memory(torch)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, num_beams=1,
                                    max_new_tokens=32, use_cache=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    finally:
        for handle in handles:
            handle.remove()
    after = memory(torch)
    counts = check_interface(grid, model.config.vision_config.spatial_merge_size,
                             pixel_rows, placeholders, observed)
    generated = tokens[0, inputs["input_ids"].shape[1]:].cpu().tolist()
    report = dict(data_kind="measured_qwen_single_image_interface", model_id=MODEL_ID,
        revision=REVISION, file_sha256=identities, implementation_sha256=sha256_file(Path(__file__)),
        manifest_sha256=MANIFEST_SHA, image_id=285, image_sha256=manifest["images"][0]["sha256"],
        prompt=PROMPT, pixel_budget=256*28*28, processor_use_fast=False,
        image_grid_thw=grid, pixel_values_shape=list(inputs["pixel_values"].shape),
        spatial_merge_size=model.config.vision_config.spatial_merge_size,
        image_placeholder_count=placeholders, counts=counts, observed=observed,
        input_token_count=int(inputs["input_ids"].shape[1]), output_token_ids=generated,
        output_text=processor.tokenizer.decode(generated, skip_special_tokens=True),
        decode=dict(do_sample=False, num_beams=1, max_new_tokens=32, use_cache=True),
        generation_config=model.generation_config.to_dict(),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
            transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
            dtype="bfloat16", attention="sdpa", threads=2),
        memory_before=before, memory_after=after, diagnostic_generate_seconds=seconds,
        review_status="not_reviewed",
        scope="one cold diagnostic call with hooks; no latency benchmark, TTFT, quality score or budget selection")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"counts": counts, "observed": observed,
                      "report": str(args.output_dir / "report.json")}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-model", action="store_true")
    mode.add_argument("--processor-only", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "projects/image_text_retrieval/outputs/coco_manifest.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/external/coco/val2017")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.run_model and not args.processor_only:
        print("Single-image interface probe. Explicit --run-model, --snapshot and new --output-dir required; no default download or inference.")
        return
    if args.snapshot is None or args.output_dir is None:
        parser.error("--snapshot and --output-dir required")
    if args.processor_only:
        run_processor(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
