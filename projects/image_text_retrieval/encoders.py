"""Inspectable rule-based encoders for the synthetic retrieval baseline."""

import numpy as np

from .data import BACKGROUNDS, COLORS, CaptionRecord, ImageRecord


COLOR_ORDER = ("red", "blue", "green")
SHAPE_ORDER = ("circle", "square", "triangle")
BACKGROUND_ORDER = ("light", "dark")
EMBEDDING_DIMENSION = len(COLOR_ORDER) + len(SHAPE_ORDER) + len(BACKGROUND_ORDER)


def encode_images(
    images: list[ImageRecord], include_shape: bool = True
) -> np.ndarray:
    """Extract color, shape and background attributes from rendered pixels."""
    vectors = []
    for record in images:
        color, shape, background = _infer_visual_attributes(record.pixels)
        vectors.append(_attribute_vector(color, shape, background, include_shape))
    return _normalize_rows(np.asarray(vectors))


def encode_captions(
    captions: list[CaptionRecord], include_shape: bool = True
) -> np.ndarray:
    """Parse exact and synonym attributes into the shared teaching space."""
    vectors = []
    for record in captions:
        color, shape, background = _parse_text_attributes(record.text)
        vectors.append(_attribute_vector(color, shape, background, include_shape))
    return _normalize_rows(np.asarray(vectors))


def cosine_similarity_matrix(
    image_embeddings: np.ndarray, text_embeddings: np.ndarray
) -> np.ndarray:
    """Return cosine scores after validating and normalizing both modalities."""
    image_embeddings = _normalize_rows(np.asarray(image_embeddings, dtype=float))
    text_embeddings = _normalize_rows(np.asarray(text_embeddings, dtype=float))
    if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError("embeddings must be two-dimensional")
    if image_embeddings.shape[1] != text_embeddings.shape[1]:
        raise ValueError("image and text embedding dimensions must match")
    return image_embeddings @ text_embeddings.T


def inject_caption_mismatches(
    text_embeddings: np.ndarray,
    captions: list[CaptionRecord],
    mismatch_count: int = 6,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Rotate selected exact-caption embeddings to simulate pairing errors."""
    embeddings = np.asarray(text_embeddings, dtype=float).copy()
    exact_indices = [index for index, caption in enumerate(captions) if caption.style == "exact"]
    if not 2 <= mismatch_count <= len(exact_indices):
        raise ValueError("mismatch_count must select at least two exact captions")
    selected = tuple(exact_indices[:mismatch_count])
    embeddings[list(selected)] = np.roll(embeddings[list(selected)], shift=1, axis=0)
    return embeddings, selected


def random_similarity_matrix(
    image_count: int, text_count: int, seed: int = 42
) -> np.ndarray:
    """Generate a deterministic score-only baseline with no modal information."""
    if image_count <= 0 or text_count <= 0:
        raise ValueError("image and text counts must be positive")
    return np.random.default_rng(seed).normal(size=(image_count, text_count))


def _infer_visual_attributes(pixels: np.ndarray) -> tuple[str, str, str]:
    pixels = np.asarray(pixels, dtype=float)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("images must have shape (height, width, 3)")
    corner_color = np.mean(
        np.stack((pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1])),
        axis=0,
    )
    background = min(
        BACKGROUNDS,
        key=lambda name: float(np.linalg.norm(corner_color - BACKGROUNDS[name])),
    )
    foreground_mask = np.linalg.norm(pixels - BACKGROUNDS[background], axis=2) > 0.1
    if np.count_nonzero(foreground_mask) == 0:
        raise ValueError("synthetic image contains no foreground")
    foreground_color = pixels[foreground_mask].mean(axis=0)
    color = min(
        COLORS,
        key=lambda name: float(np.linalg.norm(foreground_color - COLORS[name])),
    )
    rows, columns = np.nonzero(foreground_mask)
    bounding_area = (rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1)
    fill_ratio = np.count_nonzero(foreground_mask) / bounding_area
    if fill_ratio > 0.90:
        shape = "square"
    elif fill_ratio > 0.65:
        shape = "circle"
    else:
        shape = "triangle"
    return color, shape, background


def _parse_text_attributes(text: str) -> tuple[str, str, str]:
    lowered = text.lower()
    aliases = {
        "red": ("red", "crimson"),
        "blue": ("blue", "azure"),
        "green": ("green", "emerald"),
        "circle": ("circle", "round object"),
        "square": ("square", "box-shaped object"),
        "triangle": ("triangle", "three-sided object"),
        "light": ("light", "bright"),
        "dark": ("dark", "dim"),
    }

    def find(options: tuple[str, ...], category: str) -> str:
        matches = [name for name in options if any(alias in lowered for alias in aliases[name])]
        if len(matches) != 1:
            raise ValueError(f"caption must identify exactly one {category}")
        return matches[0]

    return (
        find(COLOR_ORDER, "color"),
        find(SHAPE_ORDER, "shape"),
        find(BACKGROUND_ORDER, "background"),
    )


def _attribute_vector(
    color: str, shape: str, background: str, include_shape: bool
) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIMENSION, dtype=float)
    vector[COLOR_ORDER.index(color)] = 1.0
    if include_shape:
        vector[len(COLOR_ORDER) + SHAPE_ORDER.index(shape)] = 1.0
    vector[len(COLOR_ORDER) + len(SHAPE_ORDER) + BACKGROUND_ORDER.index(background)] = 1.0
    return vector


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("embedding arrays must be finite and two-dimensional")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("embedding rows must be non-zero")
    return vectors / norms
