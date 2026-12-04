"""Pinned CLAP versus an existing prototype baseline on one frozen ESC split."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.signal import resample_poly

from projects.retrieval_metrics import evaluate_bidirectional, flatten_metrics
from .esc10 import build_manifest, read_pcm16, sha256_file, verify_manifest
from .main import DIRECTIONS
from .real_baseline import CLASSES, TEXTS, classification_metrics, evaluate_class_retrieval


MODEL_ID = "laion/clap-htsat-unfused"
# Official repository's SFconvertbot safetensors PR, not the pickle-only main branch.
MODEL_REVISION = "79b58ed25fc00386262a2bea4b19fd21dc4310a0"
WEIGHTS_SHA256 = "abba8294f0c63d00eb3f8d998dacd16177cc5860cad3a11618e7f361a75587fe"
ROOT = Path(__file__).resolve().parents[2]


def protocol():
    return dict(schema_version=1, model_id=MODEL_ID, revision=MODEL_REVISION,
        weights_sha256=WEIGHTS_SHA256, texts=list(TEXTS), classes=list(CLASSES),
        data="existing complete four-class manifest; folds 1-3 train, 4 validation, 5 test",
        candidate_training="none; pretrained encoder frozen, no prompt selection or adaptation",
        audio="mono PCM16 44100 Hz 5s; resample_poly(160,147) to 48000 Hz 5s",
        processor="rand_trunc, repeatpad to checkpoint 10s; no random crop for 5s inputs",
        similarity="cosine of projected audio and text embeddings; no softmax or logit scale",
        classification="mean cosine of the two fixed texts per class; argmax",
        retrieval="32 test audios and 8 texts; same-class positives; R@1/3, MRR, mAP",
        wording="report each fixed template separately; neither is selected by test scores",
        scope="fixed class matching, not open-vocabulary generalization or generation",
        pretraining_overlap="not independently audited; frozen split does not prove unseen pretraining data")


def load_inputs(dataset_root, manifest_path, baseline_path, allow_inspection=False):
    root = Path(dataset_root).resolve()
    frozen = json.loads(Path(manifest_path).read_text())
    profile = frozen.get("validation_profile")
    if profile not in ("complete", "inspection_only"):
        raise ValueError("unsupported manifest profile")
    if profile == "inspection_only" and not allow_inspection:
        raise ValueError("inspection manifest requires explicit inspection allowance")
    actual = build_manifest(root, frozen["declared_upstream_revision"], profile == "complete")
    verify_manifest(actual, frozen)
    baseline = json.loads(Path(baseline_path).read_text())
    if baseline["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("baseline manifest identity differs")
    if baseline["classes"] != list(CLASSES) or baseline["texts"] != list(TEXTS):
        raise ValueError("baseline class or text order differs")
    splits = {split: [r["filename"] for r in frozen["records"] if r["split"] == split]
              for split in ("train", "validation", "test")}
    if baseline["split_filenames"] != splits:
        raise ValueError("baseline split identities differ")
    rows = [r for r in frozen["records"] if r["split"] == "test"]
    labels = np.array([CLASSES.index(r["category"]) for r in rows])
    if baseline["test"]["labels"] != labels.tolist() or set(labels.tolist()) != set(range(4)):
        raise ValueError("baseline test label order differs or classes missing")
    scores = np.asarray(baseline["test"]["selected"]["class_scores"], dtype=float)
    classification_metrics(scores, labels)
    return root, frozen, baseline, rows, labels


def resample_audio(waveform):
    waveform = np.asarray(waveform)
    if waveform.shape != (220500,) or not np.isfinite(waveform).all():
        raise ValueError("expected finite five-second mono 44100 Hz waveform")
    result = resample_poly(waveform, 160, 147).astype(np.float32)
    if result.shape != (240000,):
        raise ValueError("unexpected resampled length")
    return result


class ClapEncoder:
    def __init__(self, allow_download=False, cache_dir=ROOT / "data/external/model-cache"):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import ClapModel, ClapProcessor

        options = dict(revision=MODEL_REVISION, cache_dir=str(cache_dir),
                       local_files_only=not allow_download)
        weights = hf_hub_download(MODEL_ID, "model.safetensors", **options)
        if sha256_file(Path(weights)) != WEIGHTS_SHA256:
            raise ValueError("pinned safetensors weight hash differs")
        self.torch = torch
        self.processor = ClapProcessor.from_pretrained(MODEL_ID, **options)
        self.model = ClapModel.from_pretrained(MODEL_ID, use_safetensors=True, **options)
        self.model.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
        feature_extractor = self.processor.feature_extractor
        if feature_extractor.sampling_rate != 48000 or feature_extractor.nb_max_samples != 480000:
            raise ValueError("unexpected processor sample rate or maximum length")
        if self.model.config.audio_config.enable_fusion:
            raise ValueError("expected non-fusion checkpoint")
        self.metadata = dict(model_id=MODEL_ID, revision=MODEL_REVISION,
            weights_sha256=WEIGHTS_SHA256, device="cpu", dtype="float32",
            frozen=True, feature_extractor=json.loads(feature_extractor.to_json_string()),
            torch=torch.__version__, transformers=importlib.metadata.version("transformers"),
            threads=dict(intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads()))

    def encode(self, waveforms, texts, batch_size=1):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("positive batch size required")
        audio, text = [], []
        start = time.perf_counter()
        with self.torch.inference_mode():
            for offset in range(0, len(waveforms), batch_size):
                inputs = self.processor(audios=waveforms[offset:offset+batch_size],
                    sampling_rate=48000, truncation="rand_trunc", padding="repeatpad", return_tensors="pt")
                audio.append(self.model.get_audio_features(**inputs).cpu().numpy())
            audio_seconds = time.perf_counter() - start
            start = time.perf_counter()
            for offset in range(0, len(texts), batch_size):
                inputs = self.processor(text=texts[offset:offset+batch_size], padding=True,
                                        truncation=False, return_tensors="pt")
                text.append(self.model.get_text_features(**inputs).cpu().numpy())
        return np.concatenate(audio), np.concatenate(text), dict(audio_seconds=audio_seconds,
            text_seconds=time.perf_counter()-start,
            scope="single encoding pass including preprocessing; not a warmed resource benchmark")


def unit_features(features, count):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or features.shape[0] != count or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError("invalid encoder feature shape or values")
    with np.errstate(over="ignore"):
        norm = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("invalid or zero encoder feature norm")
    return features / norm


def evaluate_scores(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if scores.shape != (len(labels), len(TEXTS)) or not np.isfinite(scores).all():
        raise ValueError("one finite score per audio and fixed text required")
    text_classes = np.repeat(np.arange(4), 2)
    relevance = labels[:, None] == text_classes[None, :]
    results = evaluate_bidirectional(scores, relevance, recall_ks=(1, 3), direction_names=DIRECTIONS)
    class_scores = scores.reshape(len(labels), 4, 2).mean(axis=2)
    by_template = [classification_metrics(scores[:, index::2], labels) for index in (0, 1)]
    return dict(classification=classification_metrics(class_scores, labels),
        retrieval=flatten_metrics(results), template_classification=by_template,
        template_prediction_changes=int(np.count_nonzero(np.array(by_template[0]["predictions"]) !=
                                                        np.array(by_template[1]["predictions"]))),
        first_relevant_ranks={name: result.first_relevant_ranks.tolist() for name, result in results.items()},
        relevance=relevance.tolist())


def run_comparison(inputs, encoder, batch_size=1):
    root, frozen, baseline, rows, labels = inputs
    waveforms = []
    for row in rows:
        path = root / row["relative_path"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError("test audio changed after validation")
        waveform, _ = read_pcm16(path)
        waveforms.append(resample_audio(waveform))
    audio, text, timing = encoder.encode(waveforms, [r["text"] for r in TEXTS], batch_size)
    audio, text = unit_features(audio, len(rows)), unit_features(text, len(TEXTS))
    if audio.shape[1] != text.shape[1]:
        raise ValueError("audio/text dimensions differ")
    scores = audio @ text.T
    prototype_scores = np.repeat(np.asarray(baseline["test"]["selected"]["class_scores"]), 2, axis=1)
    # Re-evaluate the saved baseline on exactly the same labels/text ordering, without fitting again.
    prototype = evaluate_scores(prototype_scores, labels)
    candidate = evaluate_scores(scores, labels)
    expected = evaluate_class_retrieval(baseline["test"]["selected"]["class_scores"], labels)
    if prototype["retrieval"] != expected["retrieval"]:
        raise ValueError("prototype evaluation contract drift")
    report = dict(schema_version=1, protocol=protocol(), model=encoder.metadata,
        validation_profile=frozen["validation_profile"], test_filenames=[r["filename"] for r in rows],
        labels=labels.tolist(), texts=list(TEXTS), prototype=prototype, candidate=candidate,
        timing=timing, batch_size=batch_size,
        changed_class_predictions=int(np.count_nonzero(np.array(prototype["classification"]["predictions"]) !=
                                                       np.array(candidate["classification"]["predictions"]))),
        errors=[dict(filename=row["filename"], expected_category=row["category"],
                     predicted_category=CLASSES[predicted])
                for row, predicted, label in zip(rows, candidate["classification"]["predictions"], labels)
                if predicted != label],
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    return report, dict(audio_features=audio, text_features=text, cosine_scores=scores,
                        prototype_scores=prototype_scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "manifest", "baseline-report", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    if args.output_dir.resolve().is_relative_to(args.dataset_root.resolve()):
        raise ValueError("output directory must be outside the raw dataset")
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    inputs = load_inputs(args.dataset_root, args.manifest, args.baseline_report)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    identities = dict(manifest_sha256=sha256_file(args.manifest), baseline_sha256=sha256_file(args.baseline_report))
    with (args.output_dir / "protocol.json").open("x") as stream:
        json.dump(dict(**protocol(), **identities), stream, indent=2, allow_nan=False)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    encoder = ClapEncoder(allow_download=args.allow_model_download)
    report, arrays = run_comparison(inputs, encoder, args.batch_size)
    np.savez(args.output_dir / "features.npz", **arrays)
    report.update(**identities, protocol_sha256=sha256_file(args.output_dir / "protocol.json"),
                  features_sha256=sha256_file(args.output_dir / "features.npz"))
    with (args.output_dir / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: report[name]["classification"] for name in ("prototype", "candidate")}, indent=2))
    print("Report:", args.output_dir / "comparison.json")


if __name__ == "__main__":
    main()
