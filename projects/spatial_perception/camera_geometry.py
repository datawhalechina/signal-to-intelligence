"""Camera models and projection helpers used by the spatial-perception project."""

import numpy as np


def make_intrinsics(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Build a pinhole-camera intrinsic matrix."""
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    return np.array([[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]])


def rotation_y(angle_radians: float) -> np.ndarray:
    """Return a right-handed rotation matrix around the y axis."""
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def translation_from_camera_center(rotation: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Convert a world-frame camera center into world-to-camera translation."""
    rotation = _validate_rotation(rotation)
    center = np.asarray(center, dtype=float)
    if center.shape != (3,):
        raise ValueError("camera center must have shape (3,)")
    return -rotation @ center


def projection_matrix(
    intrinsics: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Return K [R | t] for a world-to-camera pose."""
    intrinsics = _validate_intrinsics(intrinsics)
    rotation = _validate_rotation(rotation)
    translation = np.asarray(translation, dtype=float)
    if translation.shape != (3,):
        raise ValueError("translation must have shape (3,)")
    return intrinsics @ np.column_stack((rotation, translation))


def world_to_camera(
    points_world: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Transform row-wise world points into camera coordinates."""
    points_world = _validate_points(points_world)
    rotation = _validate_rotation(rotation)
    translation = np.asarray(translation, dtype=float)
    if translation.shape != (3,):
        raise ValueError("translation must have shape (3,)")
    return (rotation @ points_world.T).T + translation


def project_points(
    points_world: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project visible world points and return pixels plus camera-frame depth."""
    intrinsics = _validate_intrinsics(intrinsics)
    points_camera = world_to_camera(points_world, rotation, translation)
    depths = points_camera[:, 2]
    if np.any(depths <= 0):
        raise ValueError("all points must lie in front of the camera")
    homogeneous_pixels = (intrinsics @ points_camera.T).T
    pixels = homogeneous_pixels[:, :2] / homogeneous_pixels[:, 2:3]
    return pixels, depths


def reprojection_rmse(
    points_world: np.ndarray,
    observed_pixels: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    """Compute pixel RMSE between observations and a projected pose."""
    observed_pixels = np.asarray(observed_pixels, dtype=float)
    projected, _ = project_points(points_world, intrinsics, rotation, translation)
    if observed_pixels.shape != projected.shape:
        raise ValueError("observed pixels must match projected point shape")
    return float(np.sqrt(np.mean(np.sum((observed_pixels - projected) ** 2, axis=1))))


def _validate_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    return points


def _validate_intrinsics(intrinsics: np.ndarray) -> np.ndarray:
    intrinsics = np.asarray(intrinsics, dtype=float)
    if intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3)")
    if not np.isfinite(intrinsics).all() or abs(np.linalg.det(intrinsics)) < 1e-12:
        raise ValueError("intrinsics must be finite and invertible")
    return intrinsics


def _validate_rotation(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    if not np.isfinite(rotation).all():
        raise ValueError("rotation must be finite")
    return rotation
