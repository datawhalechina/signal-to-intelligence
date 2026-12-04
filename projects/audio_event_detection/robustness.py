"""Controlled noise and frequency-shift tests against unchanged audio templates."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from projects.retrieval_metrics import evaluate_bidirectional, flatten_metrics
from .data import build_dataset, synthesize_event
from .encoders import (
    cosine_similarity_matrix, encode_audio, encode_captions, infer_audio_attributes,
)
from .main import DEFAULT_OUTPUT_DIR, DIRECTIONS


def add_noise_at_snr(waveform, snr_db: float, rng: np.random.Generator):
    """Set realized noise power using whole-clip mean-square signal power."""
    waveform = np.asarray(waveform, dtype=float)
    if waveform.ndim != 1 or not np.isfinite(waveform).all() or not np.isfinite(snr_db):
        raise ValueError("expected finite one-dimensional waveform and SNR")
    power = float(np.mean(waveform**2))
    if power <= 0:
        raise ValueError("signal power must be positive")
    noise = rng.normal(size=waveform.size)
    noise *= np.sqrt(power / (10 ** (snr_db / 10) * np.mean(noise**2)))
    return waveform + noise


def run_robustness(
    seeds: tuple[int, ...] = (7, 42, 123),
    snrs: tuple[float, ...] = (-10, 0, 10, 20),
    scales: tuple[float, ...] = (0.9, 0.95, 1.0, 1.05, 1.1),
) -> dict:
    """Change one factor at a time, keeping prototypes and text candidates fixed."""
    if not seeds or not snrs or not scales:
        raise ValueError("sweep axes must not be empty")
    records, captions, relevance = build_dataset()
    text_embeddings = encode_captions(captions)
    rows = []
    conditions = [("noise_snr_db", snr, 1.0) for snr in snrs]
    conditions += [("frequency_scale", None, scale) for scale in scales]
    for factor, snr, scale in conditions:
        for seed in (seeds if snr is not None else (seeds[0],)):
            rng = np.random.default_rng(seed)
            perturbed = []
            for record in records:
                clean = synthesize_event(
                    record.event, record.rate, record.timing,
                    sample_rate=record.sample_rate, noise_std=0, frequency_scale=scale,
                )
                waveform = add_noise_at_snr(clean, snr, rng) if snr is not None else clean
                perturbed.append(replace(record, waveform=waveform))
            inferred = [infer_audio_attributes(record) for record in perturbed]
            correctness = np.array([
                attributes == (record.event, record.rate, record.timing)
                for attributes, record in zip(inferred, records)
            ])
            scores = cosine_similarity_matrix(encode_audio(perturbed), text_embeddings)
            metrics = flatten_metrics(evaluate_bidirectional(
                scores, relevance, direction_names=DIRECTIONS,
            ))
            rows.append({
                "factor": factor, "value": snr if snr is not None else scale,
                "seed": seed if snr is not None else None,
                "attribute_accuracy": float(correctness.mean()),
                "accuracy_by_event": {
                    event: float(correctness[[x.event == event for x in records]].mean())
                    for event in ("tone", "chirp", "pulse")
                },
                "metrics": metrics,
                "errors": [
                    {"audio_id": record.audio_id, "predicted": list(attributes)}
                    for record, attributes, correct in zip(records, inferred, correctness)
                    if not correct
                ],
            })
    return {
        "data_kind": "synthetic_audio_robustness",
        "contract": {
            "templates": "unchanged clean nominal-frequency prototypes",
            "noise": "whole-clip SNR including silence; independent noise per clip",
            "frequency": "clean tone/chirp shift only; pulse waveforms unchanged",
            "relevance": "same 12 clips and 24 descriptions; semantic labels unchanged",
            "seeds": list(seeds),
        },
        "rows": rows,
    }


def write_robustness_figure(result: dict, path: Path):
    """Plot seed mean/range for noise and per-event frequency-shift accuracy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    noise_rows = [row for row in result["rows"] if row["factor"] == "noise_snr_db"]
    snrs = sorted({row["value"] for row in noise_rows})
    for direction, label in zip(DIRECTIONS, ("音频→文本", "文本→音频")):
        values = [[row["metrics"][direction]["recall_at_1"]
                   for row in noise_rows if row["value"] == snr] for snr in snrs]
        axes[0].plot(snrs, [np.mean(x) for x in values], "o-", label=label)
        axes[0].fill_between(snrs, [min(x) for x in values], [max(x) for x in values], alpha=.15)
    axes[0].set_xlabel("整段信号 SNR（dB）")
    axes[0].set_ylabel("Recall@1（种子均值与极差）")
    axes[0].set_title("改变噪声，保持模板不变")
    shifts = sorted(
        [row for row in result["rows"] if row["factor"] == "frequency_scale"],
        key=lambda row: row["value"],
    )
    for event in ("tone", "chirp", "pulse"):
        axes[1].plot([row["value"] for row in shifts],
                     [row["accuracy_by_event"][event] for row in shifts], "o-",
                     label={"tone": "单音（tone）", "chirp": "扫频（chirp）", "pulse": "脉冲（pulse）"}[event])
    axes[1].set_xlabel("单音／扫频的频率倍数（脉冲不变）")
    axes[1].set_ylabel("三个属性全部正确的比例")
    axes[1].set_title("频率失配：按事件类别比较")
    for axis in axes:
        axis.set_ylim(-.03, 1.05)
        axis.grid(alpha=.25)
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tutorial-figure", type=Path)
    args = parser.parse_args()
    result = run_robustness()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "robustness_metrics.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_robustness_figure(result, args.output_dir / "audio_robustness.png")
    if args.tutorial_figure:
        write_robustness_figure(result, args.tutorial_figure)
    print(f"Saved {len(result['rows'])} controlled evaluations to {path}")


if __name__ == "__main__":
    main()
