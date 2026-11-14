"""Plot an existing held-out ESC-10 report without refitting or rescoring models."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .main import DEFAULT_OUTPUT_DIR

plt.switch_backend("Agg")


def write_figure(report_path: Path, output_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected = report["test"]["selected"]
    random = report["test"]["random"]
    classes = report["classes"]
    confusion = np.asarray(selected["classification"]["confusion_matrix"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    image = axes[0].imshow(confusion, cmap="Blues", vmin=0)
    axes[0].set_xticks(range(len(classes)), [name.replace("_", "\n") for name in classes])
    axes[0].set_yticks(range(len(classes)), classes)
    for row in range(len(classes)):
        for column in range(len(classes)):
            axes[0].text(column, row, str(confusion[row, column]), ha="center", va="center",
                         color="white" if confusion[row, column] > confusion.max() / 2 else "black")
    axes[0].set_xlabel("Predicted category")
    axes[0].set_ylabel("True category")
    axes[0].set_title("Fold 5: selected model confusion counts")
    figure.colorbar(image, ax=axes[0], fraction=.046)

    def values(result):
        return [result["classification"]["macro_f1"],
                result["retrieval"]["audio_to_text"]["recall_at_1"],
                result["retrieval"]["text_to_audio"]["recall_at_1"],
                result["retrieval"]["text_to_audio"]["map"]]

    positions = np.arange(4)
    axes[1].bar(positions - .18, values(selected), .36, label="Validation-selected prototype")
    axes[1].bar(positions + .18, values(random), .36, label="Random class scores (seed 42)")
    axes[1].set_xticks(positions, [
        "Macro F1", "Audio→Text\nRecall@1", "Text→Audio\nRecall@1", "Text→Audio\nmAP",
    ])
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(fontsize=8, loc="upper center")
    axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title("Class-level matching: inspect both retrieval directions")
    count = len(report["test"]["labels"])
    figure.suptitle(
        f"ESC-10 four-class baseline | test clips: {count} | {report['validation_profile']}\n"
        f"{report['selection']['selected_name']} | fixed class phrases, no text encoder"
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT_DIR / "real_baseline.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "real_baseline.png")
    args = parser.parse_args()
    if args.output.resolve() == args.report.resolve():
        parser.error("figure must not overwrite the source report")
    write_figure(args.report, args.output)
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
