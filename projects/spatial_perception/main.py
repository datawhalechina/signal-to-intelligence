"""Run a reproducible synthetic camera-geometry experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bundle_adjustment import (
    bundle_reprojection_rmse,
    refine_bundle_adjustment,
)
from .camera_geometry import (
    make_intrinsics,
    project_points,
    projection_matrix,
    reprojection_rmse,
    rotation_y,
    translation_from_camera_center,
)
from .depth_estimation import depth_sensitivity
from .evaluate import (
    point_errors_meters,
    point_rmse_meters,
    rotation_error_degrees,
    translation_error_meters,
)
from .pose_estimation import (
    estimate_pose_dlt,
    estimate_pose_ransac,
    refine_pose_reprojection,
    reprojection_errors,
)
from .triangulation import triangulate_points_dlt


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"


def generate_scene(seed: int = 42, point_count: int = 24) -> np.ndarray:
    """Generate non-coplanar points in front of both synthetic cameras."""
    if point_count < 8:
        raise ValueError("point count must be at least eight")
    generator = np.random.default_rng(seed)
    return np.column_stack(
        (
            generator.uniform(-1.4, 1.4, point_count),
            generator.uniform(-0.9, 0.9, point_count),
            generator.uniform(4.0, 9.0, point_count),
        )
    )


def inject_pixel_outliers(
    pixels: np.ndarray,
    outlier_ratio: float,
    generator: np.random.Generator,
    image_width: float = 1280.0,
    image_height: float = 720.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace a reproducible subset of pixel matches and return the true-inlier mask."""
    pixels = np.asarray(pixels, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixels must have shape (n, 2)")
    if not 0.0 <= outlier_ratio < 1.0:
        raise ValueError("outlier ratio must be in [0, 1)")
    outlier_count = int(round(len(pixels) * outlier_ratio))
    corrupted = pixels.copy()
    true_inliers = np.ones(len(pixels), dtype=bool)
    if outlier_count:
        indices = generator.choice(len(pixels), size=outlier_count, replace=False)
        corrupted[indices, 0] = generator.uniform(0.0, image_width, outlier_count)
        corrupted[indices, 1] = generator.uniform(0.0, image_height, outlier_count)
        true_inliers[indices] = False
    return corrupted, true_inliers


def _pose_metrics(
    rotation: np.ndarray,
    translation: np.ndarray,
    reference_rotation: np.ndarray,
    reference_translation: np.ndarray,
    points_world: np.ndarray,
    evaluation_pixels: np.ndarray,
    intrinsics: np.ndarray,
) -> dict[str, float]:
    errors = reprojection_errors(points_world, evaluation_pixels, intrinsics, rotation, translation)
    return {
        "rotation_error_deg": rotation_error_degrees(rotation, reference_rotation),
        "translation_error_m": translation_error_meters(translation, reference_translation),
        "inlier_reprojection_rmse_px": float(np.sqrt(np.mean(errors**2))),
    }


def run_experiment(
    seed: int = 42,
    pixel_noise_std: float = 0.2,
    outlier_ratio: float = 0.25,
    ransac_iterations: int = 400,
    ransac_threshold_px: float = 2.0,
) -> dict:
    """Run pose, triangulation, depth and multi-view bundle-adjustment experiments."""
    if pixel_noise_std < 0:
        raise ValueError("pixel noise standard deviation must be non-negative")
    if not 0.0 <= outlier_ratio < 0.5:
        raise ValueError("outlier ratio must be in [0, 0.5) for this experiment")
    generator = np.random.default_rng(seed + 1)
    points_world = generate_scene(seed=seed)
    intrinsics = make_intrinsics(800.0, 800.0, 640.0, 360.0)

    rotation_first = np.eye(3)
    translation_first = np.zeros(3)
    rotation_second = rotation_y(np.deg2rad(4.0))
    center_second = np.array([0.30, 0.0, 0.02])
    translation_second = translation_from_camera_center(rotation_second, center_second)

    pixels_first, _ = project_points(points_world, intrinsics, rotation_first, translation_first)
    pixels_second, _ = project_points(points_world, intrinsics, rotation_second, translation_second)
    observed_first = pixels_first + generator.normal(0.0, pixel_noise_std, pixels_first.shape)
    observed_second = pixels_second + generator.normal(0.0, pixel_noise_std, pixels_second.shape)

    projection_first = projection_matrix(intrinsics, rotation_first, translation_first)
    projection_second = projection_matrix(intrinsics, rotation_second, translation_second)
    reconstructed = triangulate_points_dlt(
        observed_first, observed_second, projection_first, projection_second
    )
    estimated_rotation, estimated_translation = estimate_pose_dlt(
        points_world, observed_second, intrinsics
    )
    point_errors = point_errors_meters(reconstructed, points_world)

    corrupted_second, true_inliers = inject_pixel_outliers(
        observed_second, outlier_ratio, generator
    )
    all_dlt_rotation, all_dlt_translation = estimate_pose_dlt(
        points_world, corrupted_second, intrinsics
    )
    ransac_rotation, ransac_translation, ransac_inliers = estimate_pose_ransac(
        points_world,
        corrupted_second,
        intrinsics,
        reprojection_threshold_px=ransac_threshold_px,
        iterations=ransac_iterations,
        seed=seed + 2,
    )
    refined_rotation, refined_translation = refine_pose_reprojection(
        points_world,
        corrupted_second,
        intrinsics,
        ransac_rotation,
        ransac_translation,
        inlier_mask=ransac_inliers,
    )
    true_positive_count = int(np.count_nonzero(ransac_inliers & true_inliers))
    predicted_inlier_count = int(np.count_nonzero(ransac_inliers))
    true_inlier_count = int(np.count_nonzero(true_inliers))
    evaluation_points = points_world[true_inliers]
    evaluation_pixels = observed_second[true_inliers]

    sensitivity = depth_sensitivity(
        disparities=(40.0, 20.0, 10.0, 5.0),
        focal_length_pixels=800.0,
        baseline_meters=0.1,
        disparity_error_pixels=0.5,
    )

    bundle_rotations = np.stack(
        [rotation_y(np.deg2rad(angle)) for angle in (0.0, 2.0, -2.0, 3.0)]
    )
    bundle_centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.30, 0.0, 0.02],
            [0.60, 0.02, 0.04],
            [0.90, -0.02, 0.06],
        ]
    )
    bundle_translations = np.stack(
        [
            translation_from_camera_center(rotation, center)
            for rotation, center in zip(bundle_rotations, bundle_centers)
        ]
    )
    bundle_pixels = np.stack(
        [
            project_points(points_world, intrinsics, rotation, translation)[0]
            for rotation, translation in zip(bundle_rotations, bundle_translations)
        ]
    )
    bundle_observations = bundle_pixels + generator.normal(
        0.0, pixel_noise_std, bundle_pixels.shape
    )
    bundle_inliers = np.ones(bundle_observations.shape[:2], dtype=bool)
    bundle_outlier_count = max(1, int(round(bundle_inliers.size * 0.05)))
    flat_outliers = generator.choice(
        bundle_inliers.size, size=bundle_outlier_count, replace=False
    )
    camera_indices, point_indices = np.unravel_index(
        flat_outliers, bundle_inliers.shape
    )
    bundle_observations[camera_indices, point_indices] += generator.normal(
        0.0, 30.0, (bundle_outlier_count, 2)
    )
    bundle_inliers[camera_indices, point_indices] = False

    initial_bundle_points = reconstructed + generator.normal(
        0.0, 0.05, reconstructed.shape
    )
    initial_bundle_rotations = bundle_rotations.copy()
    initial_bundle_translations = bundle_translations.copy()
    for camera_index, angle_offset in ((2, 1.0), (3, -1.0)):
        initial_bundle_rotations[camera_index] = (
            rotation_y(np.deg2rad(angle_offset))
            @ initial_bundle_rotations[camera_index]
        )
        initial_bundle_translations[camera_index] += np.array([0.04, -0.02, 0.03])

    initial_bundle_inlier_rmse = bundle_reprojection_rmse(
        initial_bundle_points,
        bundle_observations,
        intrinsics,
        initial_bundle_rotations,
        initial_bundle_translations,
        bundle_inliers,
    )
    bundle_result = refine_bundle_adjustment(
        initial_bundle_points,
        bundle_observations,
        intrinsics,
        initial_bundle_rotations,
        initial_bundle_translations,
        anchor_camera_count=2,
        loss="cauchy",
        f_scale=2.0,
    )
    final_bundle_inlier_rmse = bundle_reprojection_rmse(
        bundle_result.points,
        bundle_observations,
        intrinsics,
        bundle_result.rotations,
        bundle_result.translations,
        bundle_inliers,
    )
    optimized_camera_indices = range(bundle_result.anchor_camera_count, len(bundle_rotations))
    initial_rotation_errors = [
        rotation_error_degrees(initial_bundle_rotations[index], bundle_rotations[index])
        for index in optimized_camera_indices
    ]
    final_rotation_errors = [
        rotation_error_degrees(bundle_result.rotations[index], bundle_rotations[index])
        for index in optimized_camera_indices
    ]
    initial_translation_errors = [
        translation_error_meters(
            initial_bundle_translations[index], bundle_translations[index]
        )
        for index in optimized_camera_indices
    ]
    final_translation_errors = [
        translation_error_meters(bundle_result.translations[index], bundle_translations[index])
        for index in optimized_camera_indices
    ]
    return {
        "schema_version": 3,
        "config": {
            "seed": seed,
            "point_count": len(points_world),
            "pixel_noise_std": pixel_noise_std,
            "focal_length_px": 800.0,
            "triangulation_baseline_m": float(np.linalg.norm(center_second)),
            "depth_sensitivity_baseline_m": 0.1,
            "outlier_ratio": outlier_ratio,
            "ransac_iterations": ransac_iterations,
            "ransac_threshold_px": ransac_threshold_px,
        },
        "pose": {
            "rotation_error_deg": rotation_error_degrees(estimated_rotation, rotation_second),
            "translation_error_m": translation_error_meters(
                estimated_translation, translation_second
            ),
            "reprojection_rmse_px": reprojection_rmse(
                points_world,
                observed_second,
                intrinsics,
                estimated_rotation,
                estimated_translation,
            ),
        },
        "triangulation": {
            "point_rmse_m": point_rmse_meters(reconstructed, points_world),
            "median_error_m": float(np.median(point_errors)),
            "max_error_m": float(np.max(point_errors)),
        },
        "robust_pose": {
            "outlier_count": int(np.count_nonzero(~true_inliers)),
            "ransac_inlier_count": predicted_inlier_count,
            "ransac_inlier_precision": true_positive_count / predicted_inlier_count,
            "ransac_inlier_recall": true_positive_count / true_inlier_count,
            "all_correspondences_dlt": _pose_metrics(
                all_dlt_rotation,
                all_dlt_translation,
                rotation_second,
                translation_second,
                evaluation_points,
                evaluation_pixels,
                intrinsics,
            ),
            "ransac": _pose_metrics(
                ransac_rotation,
                ransac_translation,
                rotation_second,
                translation_second,
                evaluation_points,
                evaluation_pixels,
                intrinsics,
            ),
            "refined": _pose_metrics(
                refined_rotation,
                refined_translation,
                rotation_second,
                translation_second,
                evaluation_points,
                evaluation_pixels,
                intrinsics,
            ),
        },
        "depth_sensitivity": sensitivity,
        "bundle_adjustment": {
            "camera_count": len(bundle_rotations),
            "point_count": len(points_world),
            "observation_count": int(bundle_inliers.size),
            "outlier_count": bundle_outlier_count,
            "anchor_camera_count": bundle_result.anchor_camera_count,
            "gauge_constraint": "first two camera poses fixed",
            "loss": "cauchy",
            "f_scale_px": 2.0,
            "optimizer_success": bundle_result.success,
            "optimizer_nfev": bundle_result.nfev,
            "all_observation_rmse_px": {
                "before": bundle_result.initial_reprojection_rmse_px,
                "after": bundle_result.final_reprojection_rmse_px,
            },
            "true_inlier_reprojection_rmse_px": {
                "before": initial_bundle_inlier_rmse,
                "after": final_bundle_inlier_rmse,
            },
            "point_rmse_m": {
                "before": point_rmse_meters(initial_bundle_points, points_world),
                "after": point_rmse_meters(bundle_result.points, points_world),
            },
            "optimized_camera_rotation_error_deg_mean": {
                "before": float(np.mean(initial_rotation_errors)),
                "after": float(np.mean(final_rotation_errors)),
            },
            "optimized_camera_translation_error_m_mean": {
                "before": float(np.mean(initial_translation_errors)),
                "after": float(np.mean(final_translation_errors)),
            },
        },
        "points": {
            "reference": points_world.tolist(),
            "reconstructed": reconstructed.tolist(),
            "bundle_initial": initial_bundle_points.tolist(),
            "bundle_refined": bundle_result.points.tolist(),
        },
    }


def main() -> None:
    from .report import write_summary_figure

    parser = argparse.ArgumentParser(
        description="Run synthetic projection, pose, triangulation and depth experiments."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pixel-noise-std", type=float, default=0.2)
    parser.add_argument("--outlier-ratio", type=float, default=0.25)
    parser.add_argument("--ransac-iterations", type=int, default=400)
    parser.add_argument("--ransac-threshold-px", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    result = run_experiment(
        seed=args.seed,
        pixel_noise_std=args.pixel_noise_std,
        outlier_ratio=args.outlier_ratio,
        ransac_iterations=args.ransac_iterations,
        ransac_threshold_px=args.ransac_threshold_px,
    )
    figure_path = write_summary_figure(result, args.output_dir)
    result["artifacts"] = {"summary_figure": str(figure_path)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "config",
                    "pose",
                    "triangulation",
                    "robust_pose",
                    "bundle_adjustment",
                )
            },
            indent=2,
        )
    )
    print(f"Metrics saved to: {metrics_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
