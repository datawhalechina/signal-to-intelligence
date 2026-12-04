"""Deterministic synthetic images and multi-caption relevance labels."""

from dataclasses import dataclass

import numpy as np


COLORS = {
    "red": np.array([0.85, 0.12, 0.12]),
    "blue": np.array([0.10, 0.32, 0.88]),
    "green": np.array([0.10, 0.68, 0.28]),
}
BACKGROUNDS = {
    "light": np.array([0.92, 0.92, 0.92]),
    "dark": np.array([0.08, 0.08, 0.08]),
}
SHAPES = ("circle", "square", "triangle")


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    color: str
    shape: str
    background: str
    pixels: np.ndarray


@dataclass(frozen=True)
class CaptionRecord:
    caption_id: str
    image_id: str
    text: str
    style: str
    color: str
    shape: str
    background: str


def render_symbol(
    color: str, shape: str, background: str, size: int = 64
) -> np.ndarray:
    """Render one colored shape without external image dependencies."""
    if color not in COLORS or shape not in SHAPES or background not in BACKGROUNDS:
        raise ValueError("unknown synthetic image attribute")
    if size < 32:
        raise ValueError("image size must be at least 32 pixels")
    image = np.broadcast_to(BACKGROUNDS[background], (size, size, 3)).copy()
    yy, xx = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    radius = size * 0.27
    if shape == "circle":
        mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius**2
    elif shape == "square":
        mask = (np.abs(xx - center) <= radius) & (np.abs(yy - center) <= radius)
    else:
        top = size * 0.20
        bottom = size * 0.80
        relative_y = np.clip((yy - top) / (bottom - top), 0.0, 1.0)
        half_width = relative_y * radius
        mask = (yy >= top) & (yy <= bottom) & (np.abs(xx - center) <= half_width)
    image[mask] = COLORS[color]
    return image


def build_dataset() -> tuple[list[ImageRecord], list[CaptionRecord], np.ndarray]:
    """Create all attribute combinations with exact and paraphrased captions."""
    color_alias = {"red": "crimson", "blue": "azure", "green": "emerald"}
    shape_alias = {
        "circle": "round object",
        "square": "box-shaped object",
        "triangle": "three-sided object",
    }
    background_alias = {"light": "bright", "dark": "dim"}
    images = []
    captions = []
    for color in COLORS:
        for shape in SHAPES:
            for background in BACKGROUNDS:
                image_id = f"{color}-{shape}-{background}"
                images.append(
                    ImageRecord(
                        image_id=image_id,
                        color=color,
                        shape=shape,
                        background=background,
                        pixels=render_symbol(color, shape, background),
                    )
                )
                captions.extend(
                    (
                        CaptionRecord(
                            caption_id=f"{image_id}-exact",
                            image_id=image_id,
                            text=f"a {color} {shape} on a {background} background",
                            style="exact",
                            color=color,
                            shape=shape,
                            background=background,
                        ),
                        CaptionRecord(
                            caption_id=f"{image_id}-paraphrase",
                            image_id=image_id,
                            text=(
                                f"a {color_alias[color]} {shape_alias[shape]} "
                                f"against a {background_alias[background]} backdrop"
                            ),
                            style="paraphrase",
                            color=color,
                            shape=shape,
                            background=background,
                        ),
                    )
                )
    relevance = np.array(
        [[image.image_id == caption.image_id for caption in captions] for image in images],
        dtype=bool,
    )
    return images, captions, relevance
