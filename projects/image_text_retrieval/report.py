"""Visual report for synthetic image-text retrieval baselines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")


def write_summary_figure(result: dict, output_dir: Path) -> Path:
    """Plot sample images, Recall@1 and coarse/full similarity matrices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images = result["images"]
    baselines = result["baselines"]
    similarities = result["similarities"]

    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    sample_indices = (0, 3, 4, 7, 14, 17)
    mosaic = np.concatenate([images[index].pixels for index in sample_indices], axis=1)
    axes[0, 0].imshow(mosaic)
    axes[0, 0].set_xticks(
        [(position + 0.5) * images[0].pixels.shape[1] for position in range(len(sample_indices))],
        [images[index].image_id.replace("-", "\n") for index in sample_indices],
        fontsize=8,
    )
    axes[0, 0].set_yticks([])
    axes[0, 0].set_title("Synthetic images (two captions per image)")

    baseline_order = (
        "random",
        "coarse_without_shape",
        "full_attributes",
        "full_with_pairing_errors",
    )
    labels = ("Random", "Coarse\n(no shape)", "Full", "Full +\npairing errors")
    positions = np.arange(len(baseline_order))
    width = 0.36
    image_recall = [
        baselines[name]["metrics"]["image_to_text"]["recall_at_1"]
        for name in baseline_order
    ]
    text_recall = [
        baselines[name]["metrics"]["text_to_image"]["recall_at_1"]
        for name in baseline_order
    ]
    axes[0, 1].bar(positions - width / 2, image_recall, width, label="Image→Text")
    axes[0, 1].bar(positions + width / 2, text_recall, width, label="Text→Image")
    axes[0, 1].set_xticks(positions, labels)
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].set_ylabel("Recall@1")
    axes[0, 1].set_title("Bidirectional retrieval quality")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.25)

    for axis, baseline_name, title in (
        (axes[1, 0], "coarse_without_shape", "Coarse representation: shape ties"),
        (axes[1, 1], "full_attributes", "Full representation: positive pairs"),
    ):
        matrix = similarities[baseline_name]
        image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        axis.set_xlabel("Caption index")
        axis.set_ylabel("Image index")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    coarse_margin = baselines["coarse_without_shape"]["hard_negative_margin"]
    full_margin = baselines["full_attributes"]["hard_negative_margin"]
    figure.suptitle(
        "Image-text retrieval: evaluation before model scale\n"
        f"hard-negative margin coarse/full = {coarse_margin:.2f}/{full_margin:.2f}"
    )
    figure.tight_layout()
    output_path = output_dir / "image_text_retrieval_summary.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path
