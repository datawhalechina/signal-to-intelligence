"""Educational calibrated DLT pose estimation from 3D-to-2D correspondences."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as SciPyRotation


def estimate_pose_dlt(
    points_world: np.ndarray, pixels: np.ndarray, intrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a world-to-camera pose from at least six non-degenerate matches.

    This linear estimator is intentionally small and does not replace PnP with
    RANSAC and nonlinear refinement in a production system.
    """
    points_world, pixels, intrinsics = _validate_pose_inputs(points_world, pixels, intrinsics)
    if len(points_world) < 6:
        raise ValueError("calibrated DLT requires at least six correspondences")
    homogeneous_pixels = np.column_stack((pixels, np.ones(len(pixels))))
    normalized = (np.linalg.inv(intrinsics) @ homogeneous_pixels.T).T
    normalized = normalized[:, :2] / normalized[:, 2:3]
    homogeneous_points = np.column_stack((points_world, np.ones(len(points_world))))

    rows = []
    zeros = np.zeros(4)
    for point, (x_coord, y_coord) in zip(homogeneous_points, normalized):
        rows.append(np.concatenate((point, zeros, -x_coord * point)))
        rows.append(np.concatenate((zeros, point, -y_coord * point)))
    system = np.asarray(rows)
    if np.linalg.matrix_rank(system) < 11:
        raise ValueError("correspondences are degenerate for DLT pose estimation")

    _, _, right_vectors = np.linalg.svd(system)
    motion = right_vectors[-1].reshape(3, 4)
    if np.linalg.det(motion[:, :3]) < 0:
        motion = -motion

    raw_rotation = motion[:, :3]
    left_vectors, singular_values, right_rotation = np.linalg.svd(raw_rotation)
    scale = float(np.mean(singular_values))
    if scale < 1e-12:
        raise ValueError("pose scale is numerically unstable")
    rotation = left_vectors @ right_rotation
    if np.linalg.det(rotation) < 0:
        left_vectors[:, -1] *= -1
        rotation = left_vectors @ right_rotation
    translation = motion[:, 3] / scale
    return rotation, translation


def reprojection_errors(
    points_world: np.ndarray,
    pixels: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Return one pixel reprojection error per correspondence."""
    points_world, pixels, intrinsics = _validate_pose_inputs(points_world, pixels, intrinsics)
    projected, depths = _project_unchecked(points_world, intrinsics, rotation, translation)
    errors = np.linalg.norm(projected - pixels, axis=1)
    errors[depths <= 1e-8] = np.inf
    return errors


def estimate_pose_ransac(
    points_world: np.ndarray,
    pixels: np.ndarray,
    intrinsics: np.ndarray,
    reprojection_threshold_px: float = 2.0,
    iterations: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate pose with six-point DLT hypotheses and pixel-error consensus."""
    points_world, pixels, intrinsics = _validate_pose_inputs(points_world, pixels, intrinsics)
    if len(points_world) < 6:
        raise ValueError("RANSAC pose estimation requires at least six matches")
    if reprojection_threshold_px <= 0:
        raise ValueError("reprojection threshold must be positive")
    if iterations <= 0:
        raise ValueError("RANSAC iterations must be positive")

    generator = np.random.default_rng(seed)
    best_mask = None
    best_score = (-1, -np.inf)
    for _ in range(iterations):
        sample = generator.choice(len(points_world), size=6, replace=False)
        try:
            rotation, translation = estimate_pose_dlt(
                points_world[sample], pixels[sample], intrinsics
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = reprojection_errors(points_world, pixels, intrinsics, rotation, translation)
        inliers = errors <= reprojection_threshold_px
        count = int(np.count_nonzero(inliers))
        median_error = float(np.median(errors[inliers])) if count else np.inf
        score = (count, -median_error)
        if score > best_score:
            best_score = score
            best_mask = inliers

    if best_mask is None or np.count_nonzero(best_mask) < 6:
        raise ValueError("RANSAC could not find six geometrically consistent matches")

    rotation, translation = estimate_pose_dlt(
        points_world[best_mask], pixels[best_mask], intrinsics
    )
    final_errors = reprojection_errors(points_world, pixels, intrinsics, rotation, translation)
    final_mask = final_errors <= reprojection_threshold_px
    if np.count_nonzero(final_mask) >= 6:
        rotation, translation = estimate_pose_dlt(
            points_world[final_mask], pixels[final_mask], intrinsics
        )
        updated_errors = reprojection_errors(
            points_world, pixels, intrinsics, rotation, translation
        )
        updated_mask = updated_errors <= reprojection_threshold_px
        best_mask = updated_mask if np.count_nonzero(updated_mask) >= 6 else final_mask
    return rotation, translation, best_mask


def refine_pose_reprojection(
    points_world: np.ndarray,
    pixels: np.ndarray,
    intrinsics: np.ndarray,
    initial_rotation: np.ndarray,
    initial_translation: np.ndarray,
    inlier_mask: np.ndarray | None = None,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine a world-to-camera pose by minimizing pixel reprojection residuals."""
    points_world, pixels, intrinsics = _validate_pose_inputs(points_world, pixels, intrinsics)
    initial_rotation = np.asarray(initial_rotation, dtype=float)
    initial_translation = np.asarray(initial_translation, dtype=float)
    if initial_rotation.shape != (3, 3) or initial_translation.shape != (3,):
        raise ValueError("initial pose must contain a 3x3 rotation and 3-vector")
    if f_scale <= 0:
        raise ValueError("f_scale must be positive")

    if inlier_mask is None:
        inlier_mask = np.ones(len(points_world), dtype=bool)
    else:
        inlier_mask = np.asarray(inlier_mask, dtype=bool)
        if inlier_mask.shape != (len(points_world),):
            raise ValueError("inlier mask must have one value per correspondence")
    if np.count_nonzero(inlier_mask) < 4:
        raise ValueError("pose refinement requires at least four inliers")

    selected_points = points_world[inlier_mask]
    selected_pixels = pixels[inlier_mask]
    initial_parameters = np.concatenate(
        (SciPyRotation.from_matrix(initial_rotation).as_rotvec(), initial_translation)
    )

    def residuals(parameters: np.ndarray) -> np.ndarray:
        rotation = SciPyRotation.from_rotvec(parameters[:3]).as_matrix()
        projected, depths = _project_unchecked(
            selected_points, intrinsics, rotation, parameters[3:]
        )
        residual = projected - selected_pixels
        behind_camera = depths <= 1e-6
        residual[behind_camera] += 1_000.0
        return residual.ravel()

    optimized = least_squares(
        residuals,
        initial_parameters,
        loss=loss,
        f_scale=f_scale,
        max_nfev=300,
    )
    rotation = SciPyRotation.from_rotvec(optimized.x[:3]).as_matrix()
    return rotation, optimized.x[3:]


def _validate_pose_inputs(
    points_world: np.ndarray, pixels: np.ndarray, intrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points_world = np.asarray(points_world, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    intrinsics = np.asarray(intrinsics, dtype=float)
    if points_world.ndim != 2 or points_world.shape[1] != 3:
        raise ValueError("world points must have shape (n, 3)")
    if pixels.shape != (len(points_world), 2):
        raise ValueError("pixels must have shape (n, 2)")
    if intrinsics.shape != (3, 3) or abs(np.linalg.det(intrinsics)) < 1e-12:
        raise ValueError("intrinsics must be an invertible 3x3 matrix")
    if not all(np.isfinite(array).all() for array in (points_world, pixels, intrinsics)):
        raise ValueError("pose inputs must be finite")
    return points_world, pixels, intrinsics


def _project_unchecked(
    points_world: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points_camera = (np.asarray(rotation, dtype=float) @ points_world.T).T + np.asarray(
        translation, dtype=float
    )
    depths = points_camera[:, 2]
    homogeneous_pixels = (intrinsics @ points_camera.T).T
    homogeneous_depths = homogeneous_pixels[:, 2]
    safe_homogeneous_depths = np.where(
        np.abs(homogeneous_depths) < 1e-12,
        np.where(homogeneous_depths < 0, -1e-12, 1e-12),
        homogeneous_depths,
    )
    projected = homogeneous_pixels[:, :2] / safe_homogeneous_depths[:, None]
    return projected, depths
