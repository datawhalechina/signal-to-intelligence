"""Linux CPU memory attribution; separate from the latency benchmark."""

import argparse
import json
from pathlib import Path
import re

from .caption_generation import BlipCaptioner, MODEL_REVISION, ROOT
from .coco import sha256_file
from .workstation_benchmark import (prepare_workload, process_memory,
                                    quantize_linear_layers, system_metadata)


FIELDS = ("Size", "Rss", "Pss", "Private_Dirty", "Anonymous")


def parse_smaps(text):
    """Read mappings and byte counts, retaining paths containing spaces."""
    mappings = []
    current = None
    for line in text.splitlines():
        if re.match(r"^[0-9a-fA-F]+-[0-9a-fA-F]+\s", line):
            parts = line.split(None, 5)
            start, end = parts[0].split("-")
            current = dict(start=int(start, 16), end=int(end, 16),
                           path=parts[5] if len(parts) == 6 else "", bytes={})
            mappings.append(current)
        elif current is not None:
            name, _, value = line.partition(":")
            if name in FIELDS:
                number, unit = value.split()
                if unit != "kB":
                    raise ValueError("unexpected smaps unit")
                current["bytes"][name] = int(number) * 1024
    if not mappings or any(set(m["bytes"]) != set(FIELDS) for m in mappings):
        raise ValueError("complete Linux smaps mappings required")
    return mappings


def summarize_mappings(mappings, weights_path):
    groups = {name: {field: 0 for field in FIELDS} for name in
              ("model_archive", "shared_libraries", "anonymous_named_or_unnamed", "other_files")}
    for mapping in mappings:
        path = mapping["path"]
        if path == str(weights_path):
            group = "model_archive"
        elif not path or path.startswith("["):
            group = "anonymous_named_or_unnamed"
        elif ".so" in Path(path).name:
            group = "shared_libraries"
        else:
            group = "other_files"
        for field in FIELDS:
            groups[group][field] += mapping["bytes"][field]
    return groups


def parameter_inventory(model, mappings, weights_path):
    """Unique storage capacities of ordinary parameters, not packed INT8 weights.

    Only pointer/shape metadata is inspected: no tensor copies or unpacking.
    Storage capacity is logical allocation, not the number of resident pages.
    """
    archive_ranges = [(m["start"], m["end"]) for m in mappings
                      if m["path"] == str(weights_path)]
    storages = {}
    archive_parameters = []
    for name, parameter in model.named_parameters():
        storage = parameter.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        mapped = any(start <= pointer and pointer + size <= end
                     for start, end in archive_ranges)
        storages[(pointer, size)] = dict(bytes=size, archive_mapped=mapped)
        if mapped:
            archive_parameters.append(name)
    return dict(unique_storage_bytes=sum(s["bytes"] for s in storages.values()),
        archive_mapped_storage_bytes=sum(s["bytes"] for s in storages.values()
                                         if s["archive_mapped"]),
        archive_mapped_parameter_names=archive_parameters,
        scope="ordinary parameters only; excludes packed weights, buffers and allocator cache")


def snapshot(stage, weights_path, model=None):
    mappings = parse_smaps(Path("/proc/self/smaps").read_text())
    result = dict(stage=stage, status=process_memory(),
                  mappings=summarize_mappings(mappings, weights_path))
    if model is not None:
        result["parameters"] = parameter_inventory(model, mappings, weights_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("float32", "dynamic-int8"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    if args.threads < 1:
        parser.error("threads must be positive")
    weights = (ROOT / "data/external/model-cache/models--Salesforce--blip-image-captioning-base"
               / "snapshots" / MODEL_REVISION / "model.safetensors").resolve(strict=True)
    host = system_metadata()
    workload = prepare_workload(args.manifest, args.images_dir, args.reference_report)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stages = [snapshot("after_torch_import", weights)]
    captioner = BlipCaptioner(allow_download=False)
    stages.append(snapshot("after_float_load", weights, captioner.model))
    conversion = None
    if args.precision == "dynamic-int8":
        captioner.model, conversion = quantize_linear_layers(captioner.model)
        stages.append(snapshot("after_conversion", weights, captioner.model))
    for item in workload[:2]:
        captioner.caption(item["image"])
    stages.append(snapshot("after_two_warmups", weights, captioner.model))
    outputs = []
    for item in workload:
        result = captioner.caption(item["image"])
        outputs.append(dict(image_id=item["image_id"], condition=item["condition"],
                            caption=result["caption"], token_ids=result["token_ids"]))
    stages.append(snapshot("after_one_pass", weights, captioner.model))
    report = dict(schema_version=1, precision=args.precision, host=host,
        model=captioner.metadata, conversion=conversion,
        threads=dict(intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads()),
        manifest_sha256=sha256_file(args.manifest),
        reference_report_sha256=sha256_file(args.reference_report),
        weights_sha256=sha256_file(weights), weights_file_bytes=weights.stat().st_size,
        protocol=dict(warmup_calls=2, measured_passes=1, input_count=len(workload),
            scope="memory diagnostics, not a new latency benchmark",
            interventions="no cache clearing, forced GC, allocator trim or weight unpacking"),
        stages=stages, outputs=outputs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "memory_diagnostics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for stage in stages:
        print(stage["stage"], json.dumps(stage["mappings"]))
    print("Report:", args.output_dir / "memory_diagnostics.json")


if __name__ == "__main__":
    main()
