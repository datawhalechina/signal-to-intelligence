"""Visual report for the synthetic audio-event alignment project."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .encoders import stft_magnitude

plt.switch_backend("Agg")


def write_summary_figure(result: dict, output_dir: Path) -> Path:
    """Show waveforms, spectra, retrieval quality and representation failures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records = result["audio_records"]
    baselines = result["baselines"]
    similarities = result["similarities"]
    samples = [
        next(item for item in records if item.audio_id == audio_id)
        for audio_id in ("tone-low-early", "chirp-high-early", "pulse-high-late")
    ]

    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    for record in samples:
        time = np.arange(record.waveform.size) / record.sample_rate
        axes[0, 0].plot(time, record.waveform, label=record.audio_id, linewidth=1.1)
        frequency = np.fft.rfftfreq(record.waveform.size, 1 / record.sample_rate)
        magnitude = np.abs(np.fft.rfft(record.waveform))
        axes[0, 1].plot(frequency, magnitude, label=record.audio_id, linewidth=1.1)
    axes[0, 0].set_title("Waveform: event timing remains visible")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_title("Global spectrum: timing is discarded")
    axes[0, 1].set_xlabel("Frequency (Hz)")
    axes[0, 1].set_ylabel("Magnitude")
    axes[0, 1].legend(fontsize=8)

    baseline_order = (
        "random",
        "waveform_timing_only",
        "global_spectrum_without_timing",
        "event_tokens",
        "event_tokens_with_pairing_errors",
    )
    labels = (
        "Random",
        "Timing\nonly",
        "Spectrum\n(no timing)",
        "Event\ntokens",
        "Pairing\nerrors",
    )
    positions = np.arange(len(baseline_order))
    width = 0.36
    audio_recall = [
        baselines[name]["metrics"]["audio_to_text"]["recall_at_1"]
        for name in baseline_order
    ]
    text_recall = [
        baselines[name]["metrics"]["text_to_audio"]["recall_at_1"]
        for name in baseline_order
    ]
    axes[0, 2].bar(positions - width / 2, audio_recall, width, label="Audio→Text")
    axes[0, 2].bar(positions + width / 2, text_recall, width, label="Text→Audio")
    axes[0, 2].set_xticks(positions, labels)
    axes[0, 2].set_ylim(0.0, 1.05)
    axes[0, 2].set_ylabel("Recall@1")
    axes[0, 2].set_title("Bidirectional alignment needs complete attributes")
    axes[0, 2].legend()
    axes[0, 2].grid(axis="y", alpha=0.25)

    for axis, baseline_name, title in (
        (axes[1, 0], "waveform_timing_only", "Timing-only representation: many ties"),
        (
            axes[1, 1],
            "global_spectrum_without_timing",
            "Global spectrum: early/late ambiguity",
        ),
        (axes[1, 2], "event_tokens", "Event tokens: positive pairs separated"),
    ):
        image = axis.imshow(
            similarities[baseline_name],
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_xlabel("Caption index")
        axis.set_ylabel("Audio index")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle(
        "Audio-event alignment: waveform → representation → text retrieval\n"
        "Synthetic attributes are an inspectable baseline, not open-world audio understanding"
    )
    figure.tight_layout()
    output_path = output_dir / "audio_event_alignment_summary.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def write_shift_figure(
    result: dict, output_dir: Path, filename: str = "audio_time_shift_comparison.png"
) -> Path:
    """Compare an exact half-length circular shift in three representations."""
    records = result["audio_records"]
    pair = [next(x for x in records if x.audio_id == f"chirp-high-{timing}")
            for timing in ("early", "late")]
    figure, axes = plt.subplots(2, 3, figsize=(15, 7))
    magnitudes = [stft_magnitude(record.waveform) for record in pair]
    maximum = max(float(np.max(item)) for item in magnitudes)
    for row, (record, magnitude) in enumerate(zip(pair, magnitudes)):
        time = np.arange(record.waveform.size) / record.sample_rate
        axes[row, 0].plot(time, record.waveform, linewidth=0.5)
        axes[row, 0].set_title(f"Waveform: {record.timing}")
        axes[row, 0].set_xlabel("Time (s)")
        axes[row, 0].set_ylabel("Amplitude")
        frequency = np.fft.rfftfreq(record.waveform.size, 1 / record.sample_rate)
        axes[row, 1].plot(frequency, np.abs(np.fft.rfft(record.waveform)))
        axes[row, 1].set_xlim(0, 2200)
        axes[row, 1].set_title("Global magnitude spectrum (no whole-clip window)")
        axes[row, 1].set_xlabel("Frequency (Hz)")
        axes[row, 1].set_ylabel("Magnitude")
        frame_times = (np.arange(magnitude.shape[1]) * 128 + 127.5) / record.sample_rate
        frame_frequencies = np.fft.rfftfreq(256, 1 / record.sample_rate)
        db = 20 * np.log10(np.maximum(magnitude / maximum, 1e-4))
        image = axes[row, 2].pcolormesh(
            frame_times, frame_frequencies, db, shading="auto",
            vmin=-80, vmax=0, cmap="magma",
        )
        axes[row, 2].set_ylim(0, 2200)
        axes[row, 2].set_title("STFT: frequency and time remain visible")
        axes[row, 2].set_xlabel("Frame center (s)")
        axes[row, 2].set_ylabel("Frequency (Hz)")
        figure.colorbar(image, ax=axes[row, 2], label="dB relative to shared maximum")
    figure.suptitle("Controlled shift: same event and noise, moved by one second")
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return path
