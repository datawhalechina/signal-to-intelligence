"""Regression tests for the synthetic spatial-perception project."""

import numpy as np

from projects.spatial_perception.bundle_adjustment import (
    bundle_reprojection_rmse,
    refine_bundle_adjustment,
)

from projects.spatial_perception.camera_geometry import (
    make_intrinsics,
    project_points,
    projection_matrix,
    rotation_y,
    translation_from_camera_center,
)
from projects.spatial_perception.depth_estimation import (
    depth_sensitivity,
    disparity_to_depth,
)
from projects.spatial_perception.evaluate import (
    point_rmse_meters,
    rotation_error_degrees,
    translation_error_meters,
)
from projects.spatial_perception.main import (
    generate_scene,
    inject_pixel_outliers,
    run_experiment,
)
from projects.spatial_perception.pose_estimation import (
    estimate_pose_dlt,
    estimate_pose_ransac,
    refine_pose_reprojection,
    reprojection_errors,
)
from projects.spatial_perception.triangulation import triangulate_points_dlt


def test_projection_uses_world_to_camera_pose_and_positive_depth():
    intrinsics = make_intrinsics(100.0, 100.0, 50.0, 40.0)
    pixels, depths = project_points(
        np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]]),
        intrinsics,
        np.eye(3),
        np.zeros(3),
    )

    assert np.allclose(pixels, [[50.0, 40.0], [100.0, 40.0]])
    assert np.allclose(depths, [2.0, 2.0])


def test_calibrated_dlt_recovers_a_noise_free_pose():
    points = generate_scene(seed=7, point_count=16)
    intrinsics = make_intrinsics(800.0, 800.0, 640.0, 360.0)
    rotation = rotation_y(np.deg2rad(6.0))
    translation = translation_from_camera_center(rotation, np.array([0.3, 0.02, 0.0]))
    pixels, _ = project_points(points, intrinsics, rotation, translation)

    estimated_rotation, estimated_translation = estimate_pose_dlt(points, pixels, intrinsics)

    assert rotation_error_degrees(estimated_rotation, rotation) < 1e-5
    assert translation_error_meters(estimated_translation, translation) < 1e-8


def test_two_view_dlt_recovers_noise_free_points():
    points = generate_scene(seed=11, point_count=12)
    intrinsics = make_intrinsics(700.0, 700.0, 320.0, 240.0)
    first_rotation = np.eye(3)
    first_translation = np.zeros(3)
    second_rotation = np.eye(3)
    second_translation = translation_from_camera_center(second_rotation, np.array([0.25, 0.0, 0.0]))
    first_pixels, _ = project_points(points, intrinsics, first_rotation, first_translation)
    second_pixels, _ = project_points(points, intrinsics, second_rotation, second_translation)

    reconstructed = triangulate_points_dlt(
        first_pixels,
        second_pixels,
        projection_matrix(intrinsics, first_rotation, first_translation),
        projection_matrix(intrinsics, second_rotation, second_translation),
    )

    assert point_rmse_meters(reconstructed, points) < 1e-9


def test_disparity_error_has_larger_absolute_effect_at_longer_depth():
    assert disparity_to_depth(20.0, 800.0, 0.1) == 4.0
    rows = depth_sensitivity((40.0, 20.0, 10.0, 5.0), 800.0, 0.1, 0.5)

    depths = [row["depth_m"] for row in rows]
    errors = [row["max_depth_error_m"] for row in rows]
    assert depths == sorted(depths)
    assert errors == sorted(errors)
    assert errors[-1] > errors[0] * 10


def test_bundle_adjustment_fixes_gauge_and_refines_cameras_and_points():
    generator = np.random.default_rng(31)
    points = generate_scene(seed=31, point_count=18)
    intrinsics = make_intrinsics(700.0, 700.0, 320.0, 240.0)
    centers = np.array(
        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.02, 0.03], [0.9, -0.02, 0.05]]
    )
    rotations = np.stack(
        [rotation_y(np.deg2rad(angle)) for angle in (0.0, 1.5, -2.0, 2.5)]
    )
    translations = np.stack(
        [translation_from_camera_center(rotation, center) for rotation, center in zip(rotations, centers)]
    )
    observations = np.stack(
        [
            project_points(points, intrinsics, rotation, translation)[0]
            for rotation, translation in zip(rotations, translations)
        ]
    )
    observations += generator.normal(0.0, 0.15, observations.shape)

    initial_points = points + generator.normal(0.0, 0.08, points.shape)
    initial_rotations = rotations.copy()
    initial_translations = translations.copy()
    for camera_index in (2, 3):
        initial_rotations[camera_index] = (
            rotation_y(np.deg2rad(1.0)) @ initial_rotations[camera_index]
        )
        initial_translations[camera_index] += np.array([0.04, -0.02, 0.03])

    before = bundle_reprojection_rmse(
        initial_points,
        observations,
        intrinsics,
        initial_rotations,
        initial_translations,
    )
    result = refine_bundle_adjustment(
        initial_points,
        observations,
        intrinsics,
        initial_rotations,
        initial_translations,
    )
    after = bundle_reprojection_rmse(
        result.points,
        observations,
        intrinsics,
        result.rotations,
        result.translations,
    )

    assert np.allclose(result.rotations[:2], initial_rotations[:2])
    assert np.allclose(result.translations[:2], initial_translations[:2])
    assert after < before * 0.1
    assert point_rmse_meters(result.points, points) < point_rmse_meters(initial_points, points)
    assert rotation_error_degrees(result.rotations[3], rotations[3]) < 0.2


def test_robust_bundle_loss_limits_large_pixel_outliers():
    generator = np.random.default_rng(37)
    points = generate_scene(seed=37, point_count=16)
    intrinsics = make_intrinsics(650.0, 650.0, 320.0, 240.0)
    rotations = np.stack([rotation_y(np.deg2rad(angle)) for angle in (0.0, 2.0, -2.0)])
    centers = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.65, 0.01, 0.04]])
    translations = np.stack(
        [translation_from_camera_center(rotation, center) for rotation, center in zip(rotations, centers)]
    )
    clean = np.stack(
        [
            project_points(points, intrinsics, rotation, translation)[0]
            for rotation, translation in zip(rotations, translations)
        ]
    )
    observed = clean + generator.normal(0.0, 0.1, clean.shape)
    true_inliers = np.ones(observed.shape[:2], dtype=bool)
    observed[2, [1, 7, 12]] += np.array([[35.0, -30.0], [-40.0, 25.0], [30.0, 40.0]])
    true_inliers[2, [1, 7, 12]] = False
    initial_points = points + generator.normal(0.0, 0.05, points.shape)
    initial_rotations = rotations.copy()
    initial_rotations[2] = rotation_y(np.deg2rad(1.0)) @ initial_rotations[2]
    initial_translations = translations.copy()
    initial_translations[2] += np.array([0.03, -0.02, 0.02])

    robust = refine_bundle_adjustment(
        initial_points,
        observed,
        intrinsics,
        initial_rotations,
        initial_translations,
        loss="cauchy",
        f_scale=2.0,
    )
    linear = refine_bundle_adjustment(
        initial_points,
        observed,
        intrinsics,
        initial_rotations,
        initial_translations,
        loss="linear",
    )
    robust_inlier_rmse = bundle_reprojection_rmse(
        robust.points,
        observed,
        intrinsics,
        robust.rotations,
        robust.translations,
        true_inliers,
    )
    linear_inlier_rmse = bundle_reprojection_rmse(
        linear.points,
        observed,
        intrinsics,
        linear.rotations,
        linear.translations,
        true_inliers,
    )

    assert robust_inlier_rmse < linear_inlier_rmse * 0.5


def test_ransac_rejects_wrong_matches_and_refinement_reduces_pixel_error():
    generator = np.random.default_rng(19)
    points = generate_scene(seed=19, point_count=40)
    intrinsics = make_intrinsics(800.0, 800.0, 640.0, 360.0)
    rotation = rotation_y(np.deg2rad(5.0))
    translation = translation_from_camera_center(rotation, np.array([0.3, 0.0, 0.0]))
    pixels, _ = project_points(points, intrinsics, rotation, translation)
    noisy_pixels = pixels + generator.normal(0.0, 0.2, pixels.shape)
    corrupted, true_inliers = inject_pixel_outliers(noisy_pixels, 0.25, generator)

    ransac_rotation, ransac_translation, estimated_inliers = estimate_pose_ransac(
        points,
        corrupted,
        intrinsics,
        reprojection_threshold_px=2.0,
        iterations=500,
        seed=21,
    )
    refined_rotation, refined_translation = refine_pose_reprojection(
        points,
        corrupted,
        intrinsics,
        ransac_rotation,
        ransac_translation,
        inlier_mask=estimated_inliers,
    )

    true_positive_count = np.count_nonzero(estimated_inliers & true_inliers)
    assert true_positive_count / np.count_nonzero(estimated_inliers) > 0.95
    assert true_positive_count / np.count_nonzero(true_inliers) > 0.8
    before = reprojection_errors(
        points[true_inliers],
        noisy_pixels[true_inliers],
        intrinsics,
        ransac_rotation,
        ransac_translation,
    )
    after = reprojection_errors(
        points[true_inliers],
        noisy_pixels[true_inliers],
        intrinsics,
        refined_rotation,
        refined_translation,
    )
    assert np.sqrt(np.mean(after**2)) < np.sqrt(np.mean(before**2))
    assert rotation_error_degrees(refined_rotation, rotation) < 0.2


def test_project_experiment_reports_pose_depth_and_reconstruction_metrics():
    result = run_experiment(seed=42, pixel_noise_std=0.2)

    assert result["schema_version"] == 3
    assert result["pose"]["rotation_error_deg"] < 1.0
    assert result["pose"]["translation_error_m"] < 0.1
    assert result["triangulation"]["point_rmse_m"] < 0.25
    assert len(result["depth_sensitivity"]) == 4
    assert len(result["points"]["reference"]) == result["config"]["point_count"]
    assert result["robust_pose"]["ransac_inlier_precision"] > 0.95
    assert (
        result["robust_pose"]["refined"]["inlier_reprojection_rmse_px"]
        < result["robust_pose"]["ransac"]["inlier_reprojection_rmse_px"]
    )
    bundle = result["bundle_adjustment"]
    assert bundle["anchor_camera_count"] == 2
    assert bundle["gauge_constraint"] == "first two camera poses fixed"
    assert bundle["true_inlier_reprojection_rmse_px"]["after"] < 0.5
    assert (
        bundle["true_inlier_reprojection_rmse_px"]["after"]
        < bundle["true_inlier_reprojection_rmse_px"]["before"]
    )
    assert bundle["point_rmse_m"]["after"] < bundle["point_rmse_m"]["before"]


def test_geometry_functions_reject_invalid_physical_inputs():
    with np.testing.assert_raises(ValueError):
        make_intrinsics(0.0, 100.0, 0.0, 0.0)
    with np.testing.assert_raises(ValueError):
        disparity_to_depth(0.0, 800.0, 0.1)
    with np.testing.assert_raises(ValueError):
        depth_sensitivity((0.5,), 800.0, 0.1, 0.5)
    with np.testing.assert_raises(ValueError):
        run_experiment(outlier_ratio=0.5)
