"""Metrics for pose and reconstructed 3D points."""

import numpy as np


def rotation_error_degrees(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Return geodesic rotation error in degrees."""
    estimated = np.asarray(estimated, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if estimated.shape != (3, 3) or reference.shape != (3, 3):
        raise ValueError("rotations must have shape (3, 3)")
    relative = estimated @ reference.T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def translation_error_meters(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Return Euclidean translation error in meters."""
    estimated = np.asarray(estimated, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if estimated.shape != (3,) or reference.shape != (3,):
        raise ValueError("translations must have shape (3,)")
    return float(np.linalg.norm(estimated - reference))


def point_errors_meters(estimated: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return a Euclidean reconstruction error for every point."""
    estimated = np.asarray(estimated, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if estimated.shape != reference.shape or estimated.ndim != 2 or estimated.shape[1] != 3:
        raise ValueError("point arrays must share shape (n, 3)")
    return np.linalg.norm(estimated - reference, axis=1)


def point_rmse_meters(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Return root mean squared 3D point error."""
    errors = point_errors_meters(estimated, reference)
    return float(np.sqrt(np.mean(errors**2)))
