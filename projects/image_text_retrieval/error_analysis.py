"""Hard-negative and top-ranked error analysis for synthetic retrieval."""

import numpy as np

from .data import CaptionRecord, ImageRecord


def hard_negative_margin(
    similarity: np.ndarray,
    relevance: np.ndarray,
    images: list[ImageRecord],
    captions: list[CaptionRecord],
) -> float:
    """Average best-positive minus best one-attribute-wrong caption score."""
    similarity = np.asarray(similarity, dtype=float)
    relevance = np.asarray(relevance, dtype=bool)
    margins = []
    for image_index, image in enumerate(images):
        positive_score = float(np.max(similarity[image_index, relevance[image_index]]))
        hard_negative_indices = [
            index
            for index, caption in enumerate(captions)
            if caption.image_id != image.image_id
            and _matching_attribute_count(image, caption) == 2
        ]
        if hard_negative_indices:
            negative_score = float(np.max(similarity[image_index, hard_negative_indices]))
            margins.append(positive_score - negative_score)
    if not margins:
        raise ValueError("dataset contains no one-attribute hard negatives")
    return float(np.mean(margins))


def image_to_text_errors(
    similarity: np.ndarray,
    relevance: np.ndarray,
    images: list[ImageRecord],
    captions: list[CaptionRecord],
) -> list[dict[str, object]]:
    """Return inspectable top-1 errors with their shared attributes."""
    similarity = np.asarray(similarity, dtype=float)
    relevance = np.asarray(relevance, dtype=bool)
    ranked = np.argsort(-similarity, axis=1, kind="stable")
    errors = []
    for image_index, image in enumerate(images):
        top_caption_index = int(ranked[image_index, 0])
        if relevance[image_index, top_caption_index]:
            continue
        caption = captions[top_caption_index]
        errors.append(
            {
                "image_id": image.image_id,
                "retrieved_caption_id": caption.caption_id,
                "retrieved_text": caption.text,
                "score": float(similarity[image_index, top_caption_index]),
                "matching_attribute_count": _matching_attribute_count(image, caption),
                "wrong_attributes": [
                    attribute
                    for attribute in ("color", "shape", "background")
                    if getattr(image, attribute) != getattr(caption, attribute)
                ],
            }
        )
    return errors


def _matching_attribute_count(image: ImageRecord, caption: CaptionRecord) -> int:
    return sum(
        getattr(image, attribute) == getattr(caption, attribute)
        for attribute in ("color", "shape", "background")
    )
