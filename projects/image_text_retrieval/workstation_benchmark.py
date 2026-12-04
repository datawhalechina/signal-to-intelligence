"""Warmed serial CPU caption latency and process RSS on the current Linux host."""

import argparse
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from .caption_generation import BlipCaptioner, DECODE, MODEL_ID, MODEL_REVISION, degraded_view, pixel_sha256
from .coco import load_manifest, sha256_file


def parse_memory_status(text):
    fields = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            number, unit = value.split()
            if unit != "kB":
                raise ValueError("unexpected proc memory unit")
            fields[name + "_bytes"] = int(number) * 1024
    if len(fields) != 2:
        raise ValueError("Linux RSS and high-water fields required")
    return fields


def process_memory():
    return parse_memory_status(Path("/proc/self/status").read_text())


def system_metadata():
    cpu = Path("/proc/cpuinfo").read_text()
    model = next(line.split(":", 1)[1].strip() for line in cpu.splitlines()
                 if line.startswith("model name"))
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return dict(cpu_model=model, logical_cpu_count=os.cpu_count(),
        process_affinity=sorted(os.sched_getaffinity(0)),
        memory_total_bytes=int(memory["MemTotal"].split()[0])*1024,
        memory_available_bytes_at_start=int(memory["MemAvailable"].split()[0])*1024,
        platform=platform.platform(), python=platform.python_version(),
        load_average=list(os.getloadavg()), gpu_used=False)


def prepare_workload(manifest_path, image_root, reference_path):
    from PIL import Image

    reference = json.loads(Path(reference_path).read_text())
    if reference.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("reference and manifest identities differ")
    model = reference["model"]
    if (model["model_id"] != MODEL_ID or model["revision"] != MODEL_REVISION
            or model["decode"] != DECODE):
        raise ValueError("reference uses a different model or decoding configuration")
    manifest, paths, _, _ = load_manifest(manifest_path, image_root)
    available = {r["id"]: (r, p) for r, p in zip(manifest["images"], paths)}
    samples = reference["samples"]
    ids = [s["image_id"] for s in samples]
    if not ids or ids != sorted(set(ids)):
        raise ValueError("reference sample IDs must be nonempty, unique and sorted")
    workload = []
    for sample in samples:
        record, path = available[sample["image_id"]]
        if sample["source_sha256"] != record["sha256"]:
            raise ValueError("reference source hash changed")
        with Image.open(path) as source:
            original = source.convert("RGB")
        low, _ = degraded_view(original, reference["transformation"]["long_edge"])
        for condition, view in (("original", original), ("low_detail", low)):
            expected = sample["conditions"][condition]
            if pixel_sha256(view) != expected["pixel_sha256"]:
                raise ValueError("reference pixels changed")
            workload.append(dict(image_id=record["id"], condition=condition,
                                 image=view, expected=expected))
    return workload


def latency_statistics(seconds):
    values = np.asarray(seconds, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("durations must be a nonempty finite nonnegative vector")
    return dict(count=len(values), mean_seconds=float(values.mean()),
        median_seconds=float(np.median(values)), p95_seconds=float(np.quantile(values, 0.95)),
        min_seconds=float(values.min()), max_seconds=float(values.max()))


def quantize_linear_layers(model, engine="x86"):
    """In-place CPU dynamic INT8 Linear conversion; remaining operations stay float."""
    import torch
    from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear

    if engine not in torch.backends.quantized.supported_engines or engine == "none":
        raise ValueError("requested quantization engine is unavailable")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("start from a CPU float32 model")
    names = [name for name, module in model.named_modules() if type(module) is torch.nn.Linear]
    if not names:
        raise ValueError("no supported Linear layers to quantize")
    torch.backends.quantized.engine = engine
    converted = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    actual = [name for name, module in converted.named_modules() if isinstance(module, DynamicLinear)]
    if set(actual) != set(names):
        raise ValueError("conversion coverage differs from requested Linear layers")
    return converted, dict(engine=engine, weight_dtype="qint8", module_count=len(actual),
        module_names=actual, scope="dynamic INT8 Linear only; other modules remain float32",
        calibration="no offline dataset calibration; activation quantization occurs during execution")


def measure_workload(workload, captioner, warmup=2, repeats=3, clock=time.perf_counter):
    if (not workload or type(warmup) is not int or warmup < 1
            or type(repeats) is not int or repeats < 2):
        raise ValueError("use a nonempty workload, positive warmup and at least two repeats")
    for index in range(warmup):
        captioner.caption(workload[index % len(workload)]["image"])
    after_warmup = process_memory()
    records = []
    for repeat in range(repeats):
        for item in workload:
            start = clock()
            output = captioner.caption(item["image"])
            seconds = clock() - start
            records.append(dict(repeat=repeat, image_id=item["image_id"],
                condition=item["condition"], seconds=seconds,
                caption=output["caption"], token_ids=output["token_ids"],
                returned_token_count=len(output["token_ids"]),
                caption_matches=output["caption"] == item["expected"]["caption"],
                tokens_match=output["token_ids"] == item["expected"]["token_ids"]))
    summaries = {name: latency_statistics([r["seconds"] for r in records if r["condition"] == name])
                 for name in sorted({r["condition"] for r in records})}
    return dict(config=dict(warmup_calls=warmup, repeats=repeats, concurrency=1,
                            sample_order="reference order; original then low_detail; repeat whole workload"),
        latency=summaries, records=records,
        consistency=dict(checked_calls=len(records),
            caption_matches=sum(r["caption_matches"] for r in records),
            token_matches=sum(r["tokens_match"] for r in records),
            meaning="agreement with prior outputs, not factual accuracy"),
        memory=dict(after_warmup=after_warmup, after_measurement=process_memory()),
        scope="wall time around processor + CPU generation + decoding; inputs already decoded in RAM",
        limits=["serial fixed order; no concurrent load or streaming TTFT/TPOT",
                "p95 from a small repeated sample; not production tail latency",
                "exceptions abort the run rather than silently dropping failed calls",
                "RSS high water is process lifetime, including model loading, not VRAM or isolated weights",
                "no power measurement or edge-device claim"])


def compare_reports(baseline, candidate):
    """Pair calls only when model, data and timing protocol agree; not a quality score."""
    for field in ("manifest_sha256", "reference_report_sha256", "config", "threads"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"comparison mismatch: {field}")
    for field in ("model_id", "revision", "decode", "image_processor_config"):
        if baseline["model"][field] != candidate["model"][field]:
            raise ValueError(f"comparison mismatch: model {field}")
    for field in ("cpu_model", "platform", "process_affinity"):
        if baseline["host"][field] != candidate["host"][field]:
            raise ValueError(f"comparison mismatch: host {field}")
    if baseline["precision"] != "float32" or candidate["precision"] != "dynamic-int8":
        raise ValueError("compare float32 baseline with dynamic-int8 candidate")

    def index(records):
        result = {}
        for record in records:
            key = (record["repeat"], record["image_id"], record["condition"])
            if key in result:
                raise ValueError("duplicate measured call")
            result[key] = record
        return result

    before, after = index(baseline["records"]), index(candidate["records"])
    if not before or set(before) != set(after):
        raise ValueError("measured call identities differ")
    inputs = sorted({key[1:] for key in before})
    changes = []
    for identifier, condition in inputs:
        keys = sorted(key for key in before if key[1:] == (identifier, condition))
        first, second = before[keys[0]], after[keys[0]]
        def stable(records):
            return all(records[key]["caption"] == records[keys[0]]["caption"]
                       and records[key]["token_ids"] == records[keys[0]]["token_ids"] for key in keys)
        changes.append(dict(image_id=identifier, condition=condition,
            baseline_caption=first["caption"], candidate_caption=second["caption"],
            baseline_tokens=len(first["token_ids"]), candidate_tokens=len(second["token_ids"]),
            caption_changed=any(before[key]["caption"] != after[key]["caption"] for key in keys),
            baseline_stable=stable(before), candidate_stable=stable(after)))
    return dict(paired_calls=len(before), inputs=changes,
        changed_inputs=sum(row["caption_changed"] for row in changes),
        meaning="output change and repetition stability; not factual accuracy or acceptance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--precision", choices=("float32", "dynamic-int8"), default="float32")
    parser.add_argument("--quant-engine", default="x86")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    if min(args.threads, args.warmup) < 1 or args.repeats < 2:
        parser.error("threads/warmup must be positive and repeats at least two")
    host = system_metadata()
    workload = prepare_workload(args.manifest, args.images_dir, args.reference_report)
    before_load = process_memory()
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    captioner = BlipCaptioner(allow_download=False)
    load_seconds = time.perf_counter() - start
    after_load = process_memory()
    conversion = None
    if args.precision == "dynamic-int8":
        start = time.perf_counter()
        captioner.model, conversion = quantize_linear_layers(captioner.model, args.quant_engine)
        conversion["seconds"] = time.perf_counter() - start
        conversion["memory_after_conversion"] = process_memory()
        captioner.metadata["dtype"] = "mixed: dynamic INT8 Linear weights and remaining float32"
        captioner.metadata["quantization"] = conversion
    report = measure_workload(workload, captioner, args.warmup, args.repeats)
    report.update(schema_version=1, task=f"current-workstation CPU {args.precision} caption benchmark",
        precision=args.precision,
        host=host, model=captioner.metadata, model_load_seconds=load_seconds,
        threads=dict(intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                     omp=os.environ.get("OMP_NUM_THREADS"), openblas=os.environ.get("OPENBLAS_NUM_THREADS")),
        reference_report_sha256=sha256_file(args.reference_report),
        manifest_sha256=sha256_file(args.manifest))
    report["memory"].update(before_model_import=before_load, after_model_load=after_load)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "workstation_benchmark.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"latency": report["latency"], "memory": report["memory"],
                      "consistency": report["consistency"]}, indent=2))


if __name__ == "__main__":
    main()
