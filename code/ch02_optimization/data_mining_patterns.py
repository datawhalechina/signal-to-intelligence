"""Signal-pattern mining demo for PCA, clustering and anomaly scoring."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")

OUTPUT_PATH = Path("assets/ch02_data_mining_patterns.png")
FEATURE_NAMES = (
    "mean",
    "std",
    "rms",
    "peak_abs",
    "crest_factor",
    "spectral_centroid_hz",
    "dominant_frequency_hz",
    "high_band_ratio",
)


def generate_signal_dataset(
    seed: int = 42,
    samples_per_group: int = 36,
    anomaly_fraction: float = 0.10,
    sample_rate_hz: float = 128.0,
    sample_count: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate three operating modes plus hidden impulsive anomalies."""
    if samples_per_group < 8:
        raise ValueError("samples_per_group must be at least eight")
    if not 0.0 < anomaly_fraction < 0.3:
        raise ValueError("anomaly_fraction must be between zero and 0.3")
    generator = np.random.default_rng(seed)
    time = np.arange(sample_count) / sample_rate_hz
    frequencies = (7.0, 14.0, 24.0)
    signals = []
    group_labels = []
    for group_index, frequency in enumerate(frequencies):
        for _ in range(samples_per_group):
            amplitude = generator.normal(1.0, 0.08)
            phase = generator.uniform(0.0, 2.0 * np.pi)
            signal = amplitude * np.sin(2.0 * np.pi * frequency * time + phase)
            signal += 0.18 * np.sin(2.0 * np.pi * 2.0 * frequency * time + phase / 2.0)
            signal += generator.normal(0.0, 0.12, sample_count)
            signals.append(signal)
            group_labels.append(group_index)

    signals = np.asarray(signals, dtype=float)
    group_labels = np.asarray(group_labels, dtype=int)
    anomaly_labels = np.zeros(len(signals), dtype=bool)
    anomaly_count = max(1, int(round(len(signals) * anomaly_fraction)))
    anomaly_indices = generator.choice(len(signals), size=anomaly_count, replace=False)
    anomaly_labels[anomaly_indices] = True
    for sample_index in anomaly_indices:
        impulse_locations = generator.choice(sample_count, size=4, replace=False)
        signals[sample_index, impulse_locations] += generator.choice(
            (-1.0, 1.0), size=4
        ) * generator.uniform(3.5, 5.0, size=4)
        signals[sample_index] += 0.35 * np.sin(
            2.0 * np.pi * 48.0 * time + generator.uniform(0.0, 2.0 * np.pi)
        )
    return signals, group_labels, anomaly_labels, time


def extract_signal_features(signals: np.ndarray, sample_rate_hz: float = 128.0) -> np.ndarray:
    """Extract simple time- and frequency-domain features per signal window."""
    signals = np.asarray(signals, dtype=float)
    if signals.ndim != 2 or signals.shape[1] < 8:
        raise ValueError("signals must have shape (sample_count, time_count)")
    if sample_rate_hz <= 0:
        raise ValueError("sample rate must be positive")
    means = signals.mean(axis=1)
    standard_deviations = signals.std(axis=1)
    rms = np.sqrt(np.mean(signals**2, axis=1))
    peaks = np.max(np.abs(signals), axis=1)
    crest_factors = peaks / np.maximum(rms, 1e-12)

    frequencies = np.fft.rfftfreq(signals.shape[1], d=1.0 / sample_rate_hz)
    power = np.abs(np.fft.rfft(signals, axis=1)) ** 2
    power[:, 0] = 0.0
    total_power = np.maximum(power.sum(axis=1), 1e-12)
    spectral_centroids = (power * frequencies[None, :]).sum(axis=1) / total_power
    dominant_frequencies = frequencies[np.argmax(power, axis=1)]
    high_band_ratios = power[:, frequencies >= 35.0].sum(axis=1) / total_power
    return np.column_stack(
        (
            means,
            standard_deviations,
            rms,
            peaks,
            crest_factors,
            spectral_centroids,
            dominant_frequencies,
            high_band_ratios,
        )
    )


def standardize_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize columns and return transformed features, means and scales."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("features must be a two-dimensional sample matrix")
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales = np.where(scales < 1e-12, 1.0, scales)
    return (features - means) / scales, means, scales


def pca_projection(
    features: np.ndarray, component_count: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Project centered features with SVD and return explained-variance ratios."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not 1 <= component_count <= features.shape[1]:
        raise ValueError("component_count must fit the feature dimension")
    centered = features - features.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ right_vectors[:component_count].T
    variances = singular_values**2 / max(len(features) - 1, 1)
    total_variance = np.sum(variances)
    ratios = variances[:component_count] / max(total_variance, 1e-12)
    return projected, ratios


def kmeans(
    features: np.ndarray,
    cluster_count: int,
    seed: int = 42,
    max_iterations: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic k-means++ initialization and Lloyd updates."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not 1 < cluster_count <= len(features):
        raise ValueError("cluster_count must be between two and sample count")
    generator = np.random.default_rng(seed)
    centers = [features[generator.integers(len(features))]]
    for _ in range(1, cluster_count):
        squared_distances = np.min(
            np.sum((features[:, None, :] - np.asarray(centers)[None, :, :]) ** 2, axis=2),
            axis=1,
        )
        if squared_distances.sum() < 1e-12:
            candidate = generator.integers(len(features))
        else:
            candidate = generator.choice(
                len(features), p=squared_distances / squared_distances.sum()
            )
        centers.append(features[candidate])
    centers = np.asarray(centers)

    labels = np.zeros(len(features), dtype=int)
    for _ in range(max_iterations):
        distances = np.sum(
            (features[:, None, :] - centers[None, :, :]) ** 2, axis=2
        )
        updated_labels = np.argmin(distances, axis=1)
        updated_centers = centers.copy()
        for cluster_index in range(cluster_count):
            members = features[updated_labels == cluster_index]
            if len(members):
                updated_centers[cluster_index] = members.mean(axis=0)
        if np.array_equal(updated_labels, labels) and np.allclose(updated_centers, centers):
            labels = updated_labels
            centers = updated_centers
            break
        labels = updated_labels
        centers = updated_centers
    return labels, centers


def cluster_purity(
    cluster_labels: np.ndarray, reference_labels: np.ndarray, evaluation_mask: np.ndarray
) -> float:
    """Compute cluster purity using hidden labels only for final evaluation."""
    cluster_labels = np.asarray(cluster_labels)
    reference_labels = np.asarray(reference_labels)
    evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
    if cluster_labels.shape != reference_labels.shape or evaluation_mask.shape != cluster_labels.shape:
        raise ValueError("labels and evaluation mask must share one-dimensional shape")
    correct = 0
    for cluster_index in np.unique(cluster_labels[evaluation_mask]):
        members = reference_labels[evaluation_mask & (cluster_labels == cluster_index)]
        if len(members):
            correct += int(np.max(np.bincount(members.astype(int))))
    return correct / int(np.count_nonzero(evaluation_mask))


def run_experiment(seed: int = 42, review_fraction: float = 0.12) -> dict:
    """Run the full unsupervised experiment and return inspectable arrays and metrics."""
    if not 0.0 < review_fraction < 0.5:
        raise ValueError("review_fraction must be between zero and 0.5")
    signals, group_labels, anomaly_labels, time = generate_signal_dataset(seed=seed)
    features = extract_signal_features(signals)
    standardized, means, scales = standardize_features(features)
    raw_clusters, _ = kmeans(features, cluster_count=3, seed=seed)
    clusters, centers = kmeans(standardized, cluster_count=3, seed=seed)
    projection, explained_variance = pca_projection(standardized, component_count=2)

    distances = np.linalg.norm(standardized - centers[clusters], axis=1)
    review_count = max(1, int(np.ceil(len(distances) * review_fraction)))
    threshold = np.partition(distances, -review_count)[-review_count]
    flagged = distances >= threshold
    true_positives = int(np.count_nonzero(flagged & anomaly_labels))
    precision = true_positives / max(int(np.count_nonzero(flagged)), 1)
    recall = true_positives / max(int(np.count_nonzero(anomaly_labels)), 1)
    normal_mask = ~anomaly_labels
    return {
        "data_kind": "synthetic_signal_windows",
        "seed": seed,
        "signals": signals,
        "time": time,
        "features": features,
        "feature_names": FEATURE_NAMES,
        "feature_means": means,
        "feature_scales": scales,
        "projection": projection,
        "group_labels": group_labels,
        "anomaly_labels": anomaly_labels,
        "cluster_labels": clusters,
        "flagged_anomalies": flagged,
        "metrics": {
            "sample_count": len(signals),
            "feature_count": features.shape[1],
            "pca_explained_variance_ratio": explained_variance.tolist(),
            "raw_feature_cluster_purity": cluster_purity(
                raw_clusters, group_labels, normal_mask
            ),
            "standardized_feature_cluster_purity": cluster_purity(
                clusters, group_labels, normal_mask
            ),
            "anomaly_review_fraction": review_fraction,
            "anomaly_threshold_distance": float(threshold),
            "anomaly_precision": precision,
            "anomaly_recall": recall,
        },
    }


def write_figure(result: dict, output_path: Path = OUTPUT_PATH) -> Path:
    """Write raw-signal and PCA views without using labels during fitting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    signals = result["signals"]
    time = result["time"]
    groups = result["group_labels"]
    anomalies = result["anomaly_labels"]
    projection = result["projection"]
    clusters = result["cluster_labels"]
    flagged = result["flagged_anomalies"]

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    for group_index, color in enumerate(("#2563eb", "#7c3aed", "#0f766e")):
        sample_index = int(np.flatnonzero((groups == group_index) & ~anomalies)[0])
        axes[0].plot(time, signals[sample_index], color=color, label=f"Mode {group_index}")
    anomaly_index = int(np.flatnonzero(anomalies)[0])
    axes[0].plot(time, signals[anomaly_index], color="#dc2626", alpha=0.8, label="Anomaly")
    axes[0].set_title("Synthetic signal windows")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for group_index, color in enumerate(("#2563eb", "#7c3aed", "#0f766e")):
        mask = (groups == group_index) & ~anomalies
        axes[1].scatter(
            projection[mask, 0], projection[mask, 1], s=26, color=color, label=f"Hidden mode {group_index}"
        )
    axes[1].scatter(
        projection[anomalies, 0],
        projection[anomalies, 1],
        s=65,
        marker="x",
        color="#dc2626",
        label="Hidden anomaly",
    )
    axes[1].set_title("PCA view (labels used only for audit)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    scatter = axes[2].scatter(
        projection[:, 0], projection[:, 1], c=clusters, cmap="viridis", s=28, alpha=0.85
    )
    axes[2].scatter(
        projection[flagged, 0],
        projection[flagged, 1],
        facecolors="none",
        edgecolors="#dc2626",
        linewidths=1.8,
        s=100,
        label="Flagged for review",
    )
    axes[2].set_title("K-means and distance-based review")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    figure.colorbar(scatter, ax=axes[2], label="Cluster index")

    metrics = result["metrics"]
    figure.suptitle(
        "Signal pattern mining: representation, clustering and anomaly audit\n"
        f"raw/standardized purity={metrics['raw_feature_cluster_purity']:.2f}/"
        f"{metrics['standardized_feature_cluster_purity']:.2f}, "
        f"anomaly precision={metrics['anomaly_precision']:.2f}, "
        f"recall={metrics['anomaly_recall']:.2f}"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    result = run_experiment()
    output_path = write_figure(result)
    print("Signal-pattern mining metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")
    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
