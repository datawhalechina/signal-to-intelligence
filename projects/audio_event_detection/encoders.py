"""Inspectable signal and text encoders for the synthetic audio baseline."""

from functools import lru_cache

import numpy as np

from .data import AudioRecord, CaptionRecord, EVENTS, RATES, TIMINGS, synthesize_event


EMBEDDING_DIMENSION = len(EVENTS) + len(RATES) + len(TIMINGS)


def stft_magnitude(waveform: np.ndarray, frame_size: int = 256, hop: int = 128):
    """Return frequency-by-frame STFT magnitudes without centering or padding."""
    waveform = np.asarray(waveform, dtype=float)
    if waveform.ndim != 1 or waveform.size < frame_size:
        raise ValueError("waveform must contain at least one complete frame")
    if frame_size < 2 or hop < 1 or not np.isfinite(waveform).all():
        raise ValueError("invalid STFT parameters or nonfinite waveform")
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_size)[::hop]
    return np.abs(np.fft.rfft(frames * np.hanning(frame_size), axis=1)).T


@lru_cache(maxsize=8)
def _templates(sample_rate: int):
    """Fixed clean prototypes define this closed-set teaching vocabulary."""
    attributes = [(event, rate, timing) for event in EVENTS
                  for rate in RATES for timing in TIMINGS]
    waveforms = [synthesize_event(*item, sample_rate=sample_rate, noise_std=0)
                 for item in attributes]
    spectra = _normalize_rows(np.array([np.abs(np.fft.rfft(x)) for x in waveforms[::2]]))
    time_frequency = _normalize_rows(
        np.array([stft_magnitude(x).ravel() for x in waveforms])
    )
    return attributes, spectra, time_frequency


def infer_audio_attributes(
    record: AudioRecord, representation: str = "stft"
) -> tuple[str, str, str]:
    """Match actual spectral or STFT features to fixed clean prototypes."""
    waveform = np.asarray(record.waveform, dtype=float)
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError("waveform must be finite and one-dimensional")
    if waveform.size != 2 * record.sample_rate:
        raise ValueError("expected a two-second waveform")
    attributes, spectra, time_frequency = _templates(record.sample_rate)
    if representation == "spectrum":
        feature = _normalize_rows(np.abs(np.fft.rfft(waveform))[None, :])[0]
        index = int(np.argmax(spectra @ feature))
        event, rate, _ = attributes[2 * index]
        return event, rate, "early"  # Placeholder; spectral embeddings omit timing.
    if representation != "stft":
        raise ValueError("representation must be spectrum or stft")
    feature = _normalize_rows(stft_magnitude(waveform).ravel()[None, :])[0]
    index = int(np.argmax(time_frequency @ feature))
    return attributes[index]


def encode_audio(
    records: list[AudioRecord],
    include_event: bool = True,
    include_rate: bool = True,
    include_timing: bool = True,
    representation: str = "stft",
) -> np.ndarray:
    """Map waveform-derived attributes into an inspectable shared space."""
    vectors = []
    for record in records:
        if not include_event and not include_rate:
            midpoint = record.waveform.size // 2
            first_energy = np.sum(record.waveform[:midpoint] ** 2)
            second_energy = np.sum(record.waveform[midpoint:] ** 2)
            event, rate = EVENTS[0], RATES[0]
            timing = "early" if first_energy >= second_energy else "late"
        else:
            event, rate, timing = infer_audio_attributes(record, representation)
        if representation == "spectrum" and include_timing:
            raise ValueError("global magnitude spectrum cannot supply timing")
        vectors.append(
            _attribute_vector(
                event, rate, timing, include_event, include_rate, include_timing
            )
        )
    return _normalize_rows(np.asarray(vectors))


def encode_captions(
    captions: list[CaptionRecord],
    include_event: bool = True,
    include_rate: bool = True,
    include_timing: bool = True,
) -> np.ndarray:
    """Parse event attributes from exact and paraphrased descriptions."""
    vectors = []
    for caption in captions:
        event, rate, timing = _parse_text_attributes(caption.text)
        vectors.append(
            _attribute_vector(
                event, rate, timing, include_event, include_rate, include_timing
            )
        )
    return _normalize_rows(np.asarray(vectors))


def cosine_similarity_matrix(
    audio_embeddings: np.ndarray, text_embeddings: np.ndarray
) -> np.ndarray:
    """Return cosine scores after normalizing both modalities."""
    audio_embeddings = _normalize_rows(audio_embeddings)
    text_embeddings = _normalize_rows(text_embeddings)
    if audio_embeddings.shape[1] != text_embeddings.shape[1]:
        raise ValueError("audio and text embedding dimensions must match")
    return audio_embeddings @ text_embeddings.T


def inject_caption_mismatches(
    text_embeddings: np.ndarray,
    captions: list[CaptionRecord],
    mismatch_count: int = 4,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Rotate selected exact-caption vectors to simulate pairing pollution."""
    embeddings = np.asarray(text_embeddings, dtype=float).copy()
    exact_indices = [index for index, item in enumerate(captions) if item.style == "exact"]
    if not 2 <= mismatch_count <= len(exact_indices):
        raise ValueError("mismatch_count must select at least two exact captions")
    selected = tuple(exact_indices[:mismatch_count])
    embeddings[list(selected)] = np.roll(embeddings[list(selected)], shift=1, axis=0)
    return embeddings, selected


def random_similarity_matrix(
    audio_count: int, text_count: int, seed: int = 42
) -> np.ndarray:
    """Generate a deterministic score-only baseline without modal information."""
    if audio_count <= 0 or text_count <= 0:
        raise ValueError("audio and text counts must be positive")
    return np.random.default_rng(seed).normal(size=(audio_count, text_count))


def _parse_text_attributes(text: str) -> tuple[str, str, str]:
    lowered = text.lower()
    aliases = {
        "tone": (" tone",),
        "chirp": ("chirp", "frequency sweep"),
        "pulse": ("pulse",),
        "low": ("low-rate", "slow or low-frequency"),
        "high": ("high-rate", "fast or high-frequency"),
        "early": ("early window", "first half"),
        "late": ("late window", "second half"),
    }

    def find(options: tuple[str, ...], category: str) -> str:
        matches = [name for name in options if any(alias in lowered for alias in aliases[name])]
        if len(matches) != 1:
            raise ValueError(f"caption must identify exactly one {category}")
        return matches[0]

    return find(EVENTS, "event"), find(RATES, "rate"), find(TIMINGS, "timing")


def _attribute_vector(
    event: str,
    rate: str,
    timing: str,
    include_event: bool,
    include_rate: bool,
    include_timing: bool,
) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=float)
    if include_event:
        vector[EVENTS.index(event)] = 1.0
    if include_rate:
        vector[len(EVENTS) + RATES.index(rate)] = 1.0
    if include_timing:
        vector[len(EVENTS) + len(RATES) + TIMINGS.index(timing)] = 1.0
    return vector


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("embedding arrays must be finite and two-dimensional")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("embedding rows must be non-zero")
    return vectors / norms
