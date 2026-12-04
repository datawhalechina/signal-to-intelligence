"""Rectified-stereo depth and disparity-error sensitivity helpers."""

from collections.abc import Iterable

import numpy as np


def disparity_to_depth(
    disparity_pixels: float | np.ndarray,
    focal_length_pixels: float,
    baseline_meters: float,
) -> float | np.ndarray:
    """Convert positive rectified disparity into metric depth."""
    disparities = np.asarray(disparity_pixels, dtype=float)
    if np.any(disparities <= 0):
        raise ValueError("disparity must be positive")
    if focal_length_pixels <= 0 or baseline_meters <= 0:
        raise ValueError("focal length and baseline must be positive")
    depth = focal_length_pixels * baseline_meters / disparities
    if depth.ndim == 0:
        return float(depth)
    return depth


def depth_sensitivity(
    disparities: Iterable[float],
    focal_length_pixels: float,
    baseline_meters: float,
    disparity_error_pixels: float = 0.5,
) -> list[dict[str, float]]:
    """Measure depth changes caused by a symmetric disparity perturbation."""
    if disparity_error_pixels <= 0:
        raise ValueError("disparity error must be positive")

    rows = []
    for disparity in disparities:
        disparity = float(disparity)
        if disparity <= disparity_error_pixels:
            raise ValueError("each disparity must exceed the disparity error")
        depth = disparity_to_depth(disparity, focal_length_pixels, baseline_meters)
        depth_low_disparity = disparity_to_depth(
            disparity - disparity_error_pixels, focal_length_pixels, baseline_meters
        )
        depth_high_disparity = disparity_to_depth(
            disparity + disparity_error_pixels, focal_length_pixels, baseline_meters
        )
        max_absolute_error = max(
            abs(depth_low_disparity - depth), abs(depth_high_disparity - depth)
        )
        rows.append(
            {
                "disparity_px": disparity,
                "depth_m": depth,
                "disparity_error_px": disparity_error_pixels,
                "max_depth_error_m": max_absolute_error,
                "max_relative_error": max_absolute_error / depth,
            }
        )
    return rows
