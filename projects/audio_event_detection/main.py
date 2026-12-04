"""Run offline audio-event recognition and language-alignment baselines."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from projects.retrieval_metrics import evaluate_bidirectional, flatten_metrics

from .data import build_dataset
from .encoders import (
    cosine_similarity_matrix,
    encode_audio,
    encode_captions,
    infer_audio_attributes,
    inject_caption_mismatches,
    random_similarity_matrix,
)
from .error_analysis import audio_to_text_errors, hard_negative_margin


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"
DIRECTIONS = ("audio_to_text", "text_to_audio")


def run_experiment(seed: int = 42, mismatch_count: int = 4) -> dict:
    """Compare incomplete, full and pairing-corrupted audio representations."""
    audio_records, captions, relevance = build_dataset(seed=seed)
    inferred = [infer_audio_attributes(record) for record in audio_records]
    extraction_accuracy = sum(
        attributes == (record.event, record.rate, record.timing)
        for attributes, record in zip(inferred, audio_records)
    ) / len(audio_records)

    representation_options = {
        "waveform_timing_only": (False, False, True),
        "global_spectrum_without_timing": (True, True, False),
        "event_tokens": (True, True, True),
    }
    similarities = {
        "random": random_similarity_matrix(len(audio_records), len(captions), seed=seed)
    }
    for name, options in representation_options.items():
        audio_embeddings = encode_audio(
            audio_records,
            include_event=options[0],
            include_rate=options[1],
            include_timing=options[2],
            representation="spectrum" if name == "global_spectrum_without_timing" else "stft",
        )
        text_embeddings = encode_captions(
            captions,
            include_event=options[0],
            include_rate=options[1],
            include_timing=options[2],
        )
        similarities[name] = cosine_similarity_matrix(audio_embeddings, text_embeddings)

    full_text_embeddings = encode_captions(captions)
    corrupted_text, mismatched_indices = inject_caption_mismatches(
        full_text_embeddings, captions, mismatch_count=mismatch_count
    )
    similarities["event_tokens_with_pairing_errors"] = cosine_similarity_matrix(
        encode_audio(audio_records), corrupted_text
    )

    baselines = {}
    for name, similarity in similarities.items():
        retrieval = evaluate_bidirectional(
            similarity, relevance, direction_names=DIRECTIONS
        )
        errors = audio_to_text_errors(similarity, relevance, audio_records, captions)
        baselines[name] = {
            "metrics": flatten_metrics(retrieval),
            "hard_negative_margin": hard_negative_margin(
                similarity, relevance, audio_records, captions
            ),
            "audio_to_text_error_count": len(errors),
            "audio_to_text_error_examples": errors[:5],
        }

    return {
        "schema_version": 1,
        "data_kind": "synthetic_audio_events",
        "config": {
            "seed": seed,
            "mismatch_count": mismatch_count,
            "audio_count": len(audio_records),
            "caption_count": len(captions),
            "captions_per_audio": 2,
            "sample_rate_hz": audio_records[0].sample_rate,
            "duration_seconds": 2.0,
        },
        "signal_checks": {"attribute_extraction_accuracy": extraction_accuracy},
        "evaluation_contract": {
            "directions": list(DIRECTIONS),
            "metrics": ["Recall@1", "Recall@5", "Recall@10", "MRR", "median_rank"],
            "relevance": "two captions per audio event; one audio event per caption",
            "tie_policy": "stable candidate order; ties require error inspection",
        },
        "audio_records": audio_records,
        "captions": captions,
        "relevance": relevance,
        "similarities": similarities,
        "mismatched_caption_indices": mismatched_indices,
        "baselines": baselines,
    }


def serializable_summary(result: dict) -> dict:
    """Remove waveforms and score matrices from the durable JSON report."""
    captions = result["captions"]
    return {
        "schema_version": result["schema_version"],
        "data_kind": result["data_kind"],
        "config": result["config"],
        "signal_checks": result["signal_checks"],
        "evaluation_contract": result["evaluation_contract"],
        "mismatched_caption_ids": [
            captions[index].caption_id for index in result["mismatched_caption_indices"]
        ],
        "baselines": result["baselines"],
    }


def write_audio_samples(records, output_dir: Path) -> list[Path]:
    """Write mono PCM16 clips with fixed gain, preserving relative amplitude."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for record in records:
        path = output_dir / f"{record.audio_id}.wav"
        pcm = np.round(np.clip(record.waveform * 0.5, -1, 1) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(record.sample_rate)
            audio_file.writeframes(pcm.tobytes())
        paths.append(path)
    return paths


def main() -> None:
    from .report import write_summary_figure, write_shift_figure

    parser = argparse.ArgumentParser(
        description="Run deterministic audio-event language-alignment baselines."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mismatch-count", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tutorial-figure", type=Path, help="Optional tutorial PNG export path")
    args = parser.parse_args()

    result = run_experiment(seed=args.seed, mismatch_count=args.mismatch_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = write_summary_figure(result, args.output_dir)
    shift_path = write_shift_figure(result, args.output_dir)
    if args.tutorial_figure:
        write_shift_figure(result, args.tutorial_figure.parent, args.tutorial_figure.name)
    audio_paths = write_audio_samples(result["audio_records"], args.output_dir / "audio")
    summary = serializable_summary(result)
    summary["artifacts"] = {
        "summary_figure": str(figure_path),
        "shift_figure": str(shift_path),
        "audio_samples": [str(path) for path in audio_paths],
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Metrics saved to: {metrics_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
