"""Generate an inspectable summary figure for the synthetic experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")


def write_summary_figure(result: dict, output_dir: Path) -> Path:
    """Plot true/reconstructed points and disparity-induced depth error."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = np.asarray(result["points"]["reference"], dtype=float)
    reconstructed = np.asarray(result["points"]["reconstructed"], dtype=float)
    sensitivity = result["depth_sensitivity"]

    robust_pose = result["robust_pose"]

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].scatter(reference[:, 0], reference[:, 2], label="Reference", marker="o")
    axes[0, 0].scatter(
        reconstructed[:, 0], reconstructed[:, 2], label="Triangulated", marker="x"
    )
    axes[0, 0].set_xlabel("World x (m)")
    axes[0, 0].set_ylabel("World z (m)")
    axes[0, 0].set_title("Two-view triangulation")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    depths = [row["depth_m"] for row in sensitivity]
    errors = [row["max_depth_error_m"] for row in sensitivity]
    axes[0, 1].plot(depths, errors, marker="o")
    axes[0, 1].set_xlabel("Depth (m)")
    axes[0, 1].set_ylabel("Max depth error (m)")
    axes[0, 1].set_title("Effect of ±0.5 px disparity error")
    axes[0, 1].grid(alpha=0.25)

    stage_keys = ("all_correspondences_dlt", "ransac", "refined")
    stage_labels = ("All-match\nDLT", "RANSAC", "Nonlinear\nrefinement")
    reprojection_errors = [robust_pose[key]["inlier_reprojection_rmse_px"] for key in stage_keys]
    axes[1, 0].bar(
        stage_labels, reprojection_errors, color=("#ef4444", "#f59e0b", "#10b981")
    )
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylabel("True-inlier reprojection RMSE (px, log scale)")
    axes[1, 0].set_title("Reject outliers, then refine pose")
    axes[1, 0].grid(axis="y", alpha=0.25)

    bundle = result["bundle_adjustment"]
    bundle_errors = bundle["true_inlier_reprojection_rmse_px"]
    axes[1, 1].bar(
        ("Before BA", "After BA"),
        (bundle_errors["before"], bundle_errors["after"]),
        color=("#f59e0b", "#0f766e"),
    )
    axes[1, 1].set_ylabel("True-inlier reprojection RMSE (px)")
    axes[1, 1].set_title("Multi-view joint refinement")
    axes[1, 1].grid(axis="y", alpha=0.25)

    figure.suptitle("Spatial perception: geometry, robustness and depth sensitivity")
    figure.tight_layout()
    output_path = output_dir / "spatial_perception_summary.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path
