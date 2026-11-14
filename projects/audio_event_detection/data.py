"""Deterministic synthetic audio events and paired text descriptions."""

from dataclasses import dataclass

import numpy as np


EVENTS = ("tone", "chirp", "pulse")
RATES = ("low", "high")
TIMINGS = ("early", "late")


@dataclass(frozen=True)
class AudioRecord:
    audio_id: str
    event: str
    rate: str
    timing: str
    waveform: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class CaptionRecord:
    caption_id: str
    audio_id: str
    text: str
    style: str
    event: str
    rate: str
    timing: str


def synthesize_event(
    event: str,
    rate: str,
    timing: str,
    sample_rate: int = 8000,
    duration: float = 2.0,
    rng: np.random.Generator | None = None,
    noise_std: float = 0.01,
    frequency_scale: float = 1.0,
) -> np.ndarray:
    """Create one event in the first or second half of a short waveform."""
    if event not in EVENTS or rate not in RATES or timing not in TIMINGS:
        raise ValueError("unknown synthetic audio attribute")
    if sample_rate < 8000 or duration != 2.0 or noise_std < 0:
        raise ValueError("requires 2 seconds, at least 8000 Hz and nonnegative noise")
    if not np.isfinite(frequency_scale) or not 0.8 <= frequency_scale <= 1.2:
        raise ValueError("frequency_scale must be between 0.8 and 1.2")

    sample_count = int(sample_rate * duration)
    time = np.arange(sample_count) / sample_rate
    start = 0.0
    local_time = time - start
    active = ((local_time >= 0.0) & (local_time < duration / 2)).astype(float)

    if event == "tone":
        frequency = (440.0 if rate == "low" else 1320.0) * frequency_scale
        waveform = np.sin(2 * np.pi * frequency * local_time) * active
    elif event == "chirp":
        start_frequency, end_frequency = (
            (300.0, 700.0) if rate == "low" else (1000.0, 1800.0)
        )
        start_frequency *= frequency_scale
        end_frequency *= frequency_scale
        slope = (end_frequency - start_frequency) / (duration / 2)
        phase = 2 * np.pi * (
            start_frequency * local_time + 0.5 * slope * local_time**2
        )
        waveform = np.sin(phase) * active
    else:
        waveform = np.zeros(sample_count, dtype=float)
        interval = 0.25 if rate == "low" else 0.125
        pulse_times = np.arange(start + 0.08, start + duration / 2, interval)
        pulse_indices = np.round(pulse_times * sample_rate).astype(int)
        waveform[pulse_indices] = 1.0
        kernel_time = np.arange(-int(0.004 * sample_rate), int(0.004 * sample_rate) + 1)
        kernel = np.exp(-0.5 * (kernel_time / 0.0008) ** 2)
        waveform = np.convolve(waveform, kernel, mode="same")

    generator = rng if rng is not None else np.random.default_rng(42)
    waveform = waveform + generator.normal(scale=noise_std, size=sample_count)
    if timing == "late":
        waveform = np.roll(waveform, sample_count // 2)
    return waveform.astype(float)


def build_dataset(
    seed: int = 42,
) -> tuple[list[AudioRecord], list[CaptionRecord], np.ndarray]:
    """Create event-rate-timing combinations with two captions per signal."""
    event_alias = {
        "tone": "steady tone",
        "chirp": "frequency sweep",
        "pulse": "pulse train",
    }
    rate_alias = {"low": "slow or low-frequency", "high": "fast or high-frequency"}
    timing_alias = {"early": "first half", "late": "second half"}
    generator = np.random.default_rng(seed)
    audio_records = []
    captions = []
    for event in EVENTS:
        for rate in RATES:
            pair_seed = int(generator.integers(0, 2**32))
            for timing in TIMINGS:
                audio_id = f"{event}-{rate}-{timing}"
                audio_records.append(
                    AudioRecord(
                        audio_id=audio_id,
                        event=event,
                        rate=rate,
                        timing=timing,
                        waveform=synthesize_event(
                            event, rate, timing, rng=np.random.default_rng(pair_seed)
                        ),
                        sample_rate=8000,
                    )
                )
                captions.extend(
                    (
                        CaptionRecord(
                            caption_id=f"{audio_id}-exact",
                            audio_id=audio_id,
                            text=f"a {rate}-rate {event} occurs in the {timing} window",
                            style="exact",
                            event=event,
                            rate=rate,
                            timing=timing,
                        ),
                        CaptionRecord(
                            caption_id=f"{audio_id}-paraphrase",
                            audio_id=audio_id,
                            text=(
                                f"a {event_alias[event]} with {rate_alias[rate]} activity "
                                f"appears in the {timing_alias[timing]}"
                            ),
                            style="paraphrase",
                            event=event,
                            rate=rate,
                            timing=timing,
                        ),
                    )
                )
    relevance = np.array(
        [
            [audio.audio_id == caption.audio_id for caption in captions]
            for audio in audio_records
        ],
        dtype=bool,
    )
    return audio_records, captions, relevance
