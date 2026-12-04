"""Minimal multi-view bundle adjustment with explicit gauge anchors."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as SciPyRotation


@dataclass(frozen=True)
class BundleAdjustmentResult:
    """Optimized cameras, points and diagnostics for one BA run."""

    rotations: np.ndarray
    translations: np.ndarray
    points: np.ndarray
    success: bool
    cost: float
    nfev: int
    message: str
    initial_reprojection_rmse_px: float
    final_reprojection_rmse_px: float
    anchor_camera_count: int


def bundle_reprojection_errors(
    points_world: np.ndarray,
    observations: np.ndarray,
    intrinsics: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    observation_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return one Euclidean pixel error for every visible camera-point pair."""
    (
        points_world,
        observations,
        intrinsics,
        rotations,
        translations,
        observation_mask,
    ) = _validate_bundle_inputs(
        points_world,
        observations,
        intrinsics,
        rotations,
        translations,
        observation_mask,
    )
    residuals, depths = _residual_matrix(
        points_world, observations, intrinsics, rotations, translations
    )
    errors = np.linalg.norm(residuals, axis=2)
    valid = observation_mask & (depths > 1e-6)
    output = np.full(errors.shape, np.inf, dtype=float)
    output[valid] = errors[valid]
    return output[observation_mask]


def bundle_reprojection_rmse(
    points_world: np.ndarray,
    observations: np.ndarray,
    intrinsics: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    observation_mask: np.ndarray | None = None,
) -> float:
    """Compute pixel RMSE over visible camera-point observations."""
    errors = bundle_reprojection_errors(
        points_world,
        observations,
        intrinsics,
        rotations,
        translations,
        observation_mask,
    )
    if not np.isfinite(errors).all():
        return float("inf")
    return float(np.sqrt(np.mean(errors**2)))


def refine_bundle_adjustment(
    points_world: np.ndarray,
    observations: np.ndarray,
    intrinsics: np.ndarray,
    initial_rotations: np.ndarray,
    initial_translations: np.ndarray,
    observation_mask: np.ndarray | None = None,
    anchor_camera_count: int = 2,
    loss: str = "cauchy",
    f_scale: float = 2.0,
    max_nfev: int = 300,
) -> BundleAdjustmentResult:
    """Jointly refine non-anchor cameras and 3D points by reprojection error.

    The first two cameras are fixed by default. One fixed camera removes the
    global rigid transform, while a second fixed camera with a non-zero baseline
    fixes metric scale. This small implementation assumes shared intrinsics and
    a dense camera-point observation array.
    """
    (
        points_world,
        observations,
        intrinsics,
        initial_rotations,
        initial_translations,
        observation_mask,
    ) = _validate_bundle_inputs(
        points_world,
        observations,
        intrinsics,
        initial_rotations,
        initial_translations,
        observation_mask,
    )
    camera_count = len(initial_rotations)
    if camera_count < 3:
        raise ValueError("bundle adjustment requires at least three cameras")
    if not 2 <= anchor_camera_count < camera_count:
        raise ValueError("anchor camera count must be between two and camera_count - 1")
    if f_scale <= 0:
        raise ValueError("f_scale must be positive")
    if max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    if np.count_nonzero(observation_mask) < 2 * len(points_world):
        raise ValueError("too few observations for bundle adjustment")

    variable_rotations = SciPyRotation.from_matrix(
        initial_rotations[anchor_camera_count:]
    ).as_rotvec()
    initial_parameters = np.concatenate(
        (
            variable_rotations.ravel(),
            initial_translations[anchor_camera_count:].ravel(),
            points_world.ravel(),
        )
    )
    variable_camera_count = camera_count - anchor_camera_count
    rotation_parameter_count = 3 * variable_camera_count
    translation_parameter_count = 3 * variable_camera_count

    def unpack(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rotation_end = rotation_parameter_count
        translation_end = rotation_end + translation_parameter_count
        rotations = initial_rotations.copy()
        translations = initial_translations.copy()
        rotations[anchor_camera_count:] = SciPyRotation.from_rotvec(
            parameters[:rotation_end].reshape(variable_camera_count, 3)
        ).as_matrix()
        translations[anchor_camera_count:] = parameters[
            rotation_end:translation_end
        ].reshape(variable_camera_count, 3)
        points = parameters[translation_end:].reshape(len(points_world), 3)
        return rotations, translations, points

    def residual_vector(parameters: np.ndarray) -> np.ndarray:
        rotations, translations, points = unpack(parameters)
        residuals, depths = _residual_matrix(
            points, observations, intrinsics, rotations, translations
        )
        selected = residuals[observation_mask].copy()
        behind_camera = depths[observation_mask] <= 1e-6
        selected[behind_camera] += 1_000.0
        return selected.ravel()

    initial_rmse = bundle_reprojection_rmse(
        points_world,
        observations,
        intrinsics,
        initial_rotations,
        initial_translations,
        observation_mask,
    )
    optimized = least_squares(
        residual_vector,
        initial_parameters,
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
    )
    rotations, translations, points = unpack(optimized.x)
    final_rmse = bundle_reprojection_rmse(
        points,
        observations,
        intrinsics,
        rotations,
        translations,
        observation_mask,
    )
    return BundleAdjustmentResult(
        rotations=rotations,
        translations=translations,
        points=points,
        success=bool(optimized.success),
        cost=float(optimized.cost),
        nfev=int(optimized.nfev),
        message=str(optimized.message),
        initial_reprojection_rmse_px=initial_rmse,
        final_reprojection_rmse_px=final_rmse,
        anchor_camera_count=anchor_camera_count,
    )


def _residual_matrix(
    points_world: np.ndarray,
    observations: np.ndarray,
    intrinsics: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points_camera = np.einsum("cij,pj->cpi", rotations, points_world)
    points_camera = points_camera + translations[:, None, :]
    homogeneous = np.einsum("ij,cpj->cpi", intrinsics, points_camera)
    denominators = homogeneous[:, :, 2]
    safe_denominators = np.where(
        np.abs(denominators) < 1e-12,
        np.where(denominators < 0, -1e-12, 1e-12),
        denominators,
    )
    projected = homogeneous[:, :, :2] / safe_denominators[:, :, None]
    return projected - observations, points_camera[:, :, 2]


def _validate_bundle_inputs(
    points_world: np.ndarray,
    observations: np.ndarray,
    intrinsics: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    observation_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points_world = np.asarray(points_world, dtype=float)
    observations = np.asarray(observations, dtype=float)
    intrinsics = np.asarray(intrinsics, dtype=float)
    rotations = np.asarray(rotations, dtype=float)
    translations = np.asarray(translations, dtype=float)
    if points_world.ndim != 2 or points_world.shape[1] != 3 or len(points_world) < 4:
        raise ValueError("points must have shape (n, 3) with at least four points")
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError("rotations must have shape (camera_count, 3, 3)")
    camera_count = len(rotations)
    if translations.shape != (camera_count, 3):
        raise ValueError("translations must have shape (camera_count, 3)")
    if observations.shape != (camera_count, len(points_world), 2):
        raise ValueError("observations must have shape (camera_count, point_count, 2)")
    if intrinsics.shape != (3, 3) or abs(np.linalg.det(intrinsics)) < 1e-12:
        raise ValueError("intrinsics must be an invertible 3x3 matrix")
    arrays = (points_world, observations, intrinsics, rotations, translations)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("bundle-adjustment inputs must be finite")
    if observation_mask is None:
        observation_mask = np.ones((camera_count, len(points_world)), dtype=bool)
    else:
        observation_mask = np.asarray(observation_mask, dtype=bool)
        if observation_mask.shape != (camera_count, len(points_world)):
            raise ValueError("observation mask must have shape (camera_count, point_count)")
    if not np.allclose(
        rotations @ np.transpose(rotations, (0, 2, 1)), np.eye(3), atol=1e-5
    ):
        raise ValueError("camera rotations must be orthonormal")
    return (
        points_world,
        observations,
        intrinsics,
        rotations,
        translations,
        observation_mask,
    )
