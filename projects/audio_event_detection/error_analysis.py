"""Hard-negative and top-ranked error analysis for audio-text retrieval."""

import numpy as np

from .data import AudioRecord, CaptionRecord


def hard_negative_margin(
    similarity: np.ndarray,
    relevance: np.ndarray,
    audio_records: list[AudioRecord],
    captions: list[CaptionRecord],
) -> float:
    """Average best-positive minus best one-attribute-wrong score."""
    similarity = np.asarray(similarity, dtype=float)
    relevance = np.asarray(relevance, dtype=bool)
    margins = []
    for audio_index, audio in enumerate(audio_records):
        positive = float(np.max(similarity[audio_index, relevance[audio_index]]))
        hard_indices = [
            index
            for index, caption in enumerate(captions)
            if caption.audio_id != audio.audio_id
            and _matching_attribute_count(audio, caption) == 2
        ]
        if hard_indices:
            margins.append(positive - float(np.max(similarity[audio_index, hard_indices])))
    if not margins:
        raise ValueError("dataset contains no one-attribute hard negatives")
    return float(np.mean(margins))


def audio_to_text_errors(
    similarity: np.ndarray,
    relevance: np.ndarray,
    audio_records: list[AudioRecord],
    captions: list[CaptionRecord],
) -> list[dict[str, object]]:
    """Return top-1 failures and the attributes that caused confusion."""
    similarity = np.asarray(similarity, dtype=float)
    ranked = np.argsort(-similarity, axis=1, kind="stable")
    errors = []
    for audio_index, audio in enumerate(audio_records):
        caption_index = int(ranked[audio_index, 0])
        if relevance[audio_index, caption_index]:
            continue
        caption = captions[caption_index]
        errors.append(
            {
                "audio_id": audio.audio_id,
                "retrieved_caption_id": caption.caption_id,
                "retrieved_text": caption.text,
                "score": float(similarity[audio_index, caption_index]),
                "wrong_attributes": [
                    attribute
                    for attribute in ("event", "rate", "timing")
                    if getattr(audio, attribute) != getattr(caption, attribute)
                ],
            }
        )
    return errors


def _matching_attribute_count(audio: AudioRecord, caption: CaptionRecord) -> int:
    return sum(
        getattr(audio, attribute) == getattr(caption, attribute)
        for attribute in ("event", "rate", "timing")
    )
