"""Linear triangulation for corresponding pixels in two calibrated views."""

import numpy as np


def triangulate_point_dlt(
    pixel_first: np.ndarray,
    pixel_second: np.ndarray,
    projection_first: np.ndarray,
    projection_second: np.ndarray,
) -> np.ndarray:
    """Triangulate one point with the homogeneous DLT formulation."""
    pixel_first = _validate_pixel(pixel_first)
    pixel_second = _validate_pixel(pixel_second)
    projection_first = _validate_projection(projection_first)
    projection_second = _validate_projection(projection_second)

    u_first, v_first = pixel_first
    u_second, v_second = pixel_second
    system = np.vstack(
        (
            u_first * projection_first[2] - projection_first[0],
            v_first * projection_first[2] - projection_first[1],
            u_second * projection_second[2] - projection_second[0],
            v_second * projection_second[2] - projection_second[1],
        )
    )
    _, _, right_vectors = np.linalg.svd(system)
    homogeneous_point = right_vectors[-1]
    if abs(homogeneous_point[3]) < 1e-12:
        raise ValueError("triangulation produced a point at infinity")
    return homogeneous_point[:3] / homogeneous_point[3]


def triangulate_points_dlt(
    pixels_first: np.ndarray,
    pixels_second: np.ndarray,
    projection_first: np.ndarray,
    projection_second: np.ndarray,
) -> np.ndarray:
    """Triangulate matching row-wise pixel arrays."""
    pixels_first = np.asarray(pixels_first, dtype=float)
    pixels_second = np.asarray(pixels_second, dtype=float)
    if pixels_first.ndim != 2 or pixels_first.shape[1] != 2:
        raise ValueError("first pixels must have shape (n, 2)")
    if pixels_second.shape != pixels_first.shape:
        raise ValueError("pixel arrays must have the same shape")
    return np.vstack(
        [
            triangulate_point_dlt(first, second, projection_first, projection_second)
            for first, second in zip(pixels_first, pixels_second)
        ]
    )


def _validate_pixel(pixel: np.ndarray) -> np.ndarray:
    pixel = np.asarray(pixel, dtype=float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise ValueError("pixel must be a finite array with shape (2,)")
    return pixel


def _validate_projection(projection: np.ndarray) -> np.ndarray:
    projection = np.asarray(projection, dtype=float)
    if projection.shape != (3, 4) or not np.isfinite(projection).all():
        raise ValueError("projection matrix must be finite with shape (3, 4)")
    return projection
