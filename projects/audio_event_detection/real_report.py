"""Plot an existing held-out ESC-10 report without refitting or rescoring models."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

from .main import DEFAULT_OUTPUT_DIR

plt.switch_backend("Agg")

CLASS_LABELS = {"dog": "犬吠\ndog", "rain": "雨声\nrain",
                "clock_tick": "钟表滴答\nclock_tick", "chainsaw": "电锯\nchainsaw"}


def write_figure(report_path: Path, output_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected = report["test"]["selected"]
    random = report["test"]["random"]
    classes = report["classes"]
    confusion = np.asarray(selected["classification"]["confusion_matrix"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    image = axes[0].imshow(confusion, cmap="Blues", vmin=0)
    axes[0].set_xticks(range(len(classes)), [CLASS_LABELS[name] for name in classes])
    axes[0].set_yticks(range(len(classes)), [CLASS_LABELS[name] for name in classes])
    for row in range(len(classes)):
        for column in range(len(classes)):
            axes[0].text(column, row, str(confusion[row, column]), ha="center", va="center",
                         color="white" if confusion[row, column] > confusion.max() / 2 else "black")
    axes[0].set_xlabel("预测类别")
    axes[0].set_ylabel("真实类别")
    axes[0].set_title("第 5 折：选定模型的混淆计数")
    figure.colorbar(image, ax=axes[0], fraction=.046)

    def values(result):
        return [result["classification"]["macro_f1"],
                result["retrieval"]["audio_to_text"]["recall_at_1"],
                result["retrieval"]["text_to_audio"]["recall_at_1"],
                result["retrieval"]["text_to_audio"]["map"]]

    positions = np.arange(4)
    axes[1].bar(positions - .18, values(selected), .36, label="验证集选定的原型")
    axes[1].bar(positions + .18, values(random), .36, label="随机类别分数（种子 42）")
    axes[1].set_xticks(positions, [
        "Macro F1", "音频→文本\nRecall@1", "文本→音频\nRecall@1", "文本→音频\nmAP",
    ])
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(fontsize=8, loc="upper center")
    axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title("类别级匹配：比较双向检索")
    count = len(report["test"]["labels"])
    figure.suptitle(
        f"ESC-10 四类基线｜测试录音：{count}｜{report['validation_profile']}\n"
        f"{report['selection']['selected_name']}｜固定类别短语，未使用文本编码器"
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def write_comparison_figure(report_path: Path, output_path: Path):
    """Read fixed comparison results; never encode, select a model or fit again."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    classes = report["protocol"]["classes"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, name, label in zip(axes[:2], ("prototype", "candidate"), ("信号特征原型", "冻结的 CLAP")):
        confusion = np.asarray(report[name]["classification"]["confusion_matrix"])
        if confusion.shape != (4, 4) or confusion.sum() != len(report["labels"]):
            plt.close(figure)
            raise ValueError("four-class confusion counts must match test sample count")
        axis.imshow(confusion, cmap="Blues", vmin=0, vmax=max(1, confusion.sum(axis=1).max()))
        for row in range(4):
            for column in range(4):
                axis.text(column, row, str(confusion[row, column]), ha="center", va="center",
                          color="white" if confusion[row, column] > confusion.max()/2 else "black")
        axis.set_xticks(range(4), [CLASS_LABELS[c] for c in classes])
        axis.set_yticks(range(4), [CLASS_LABELS[c] for c in classes])
        axis.set_xlabel("预测类别")
        axis.set_ylabel("真实类别")
        axis.set_title(label)
    positions = np.arange(4)
    for offset, name, label in ((-.18, "prototype", "类别原型"), (.18, "candidate", "CLAP")):
        result = report[name]
        values = [result["classification"]["macro_f1"],
                  result["retrieval"]["audio_to_text"]["recall_at_1"],
                  result["retrieval"]["text_to_audio"]["recall_at_1"],
                  result["retrieval"]["text_to_audio"]["map"]]
        axes[2].bar(positions+offset, values, .36, label=label)
    axes[2].set_xticks(positions, ["Macro F1", "音频→文本\nR@1", "文本→音频\nR@1", "文本→音频\nmAP"])
    axes[2].set_ylim(0, 1.18)
    axes[2].legend(loc="upper center", fontsize=9)
    axes[2].grid(axis="y", alpha=.2)
    axes[2].set_title("相同候选与类别级正样本")
    figure.suptitle(f"ESC-10 四类｜第 5 折：{len(report['labels'])} 段录音、8 条文本｜"
                   f"{report['validation_profile']}\n候选模型未训练；预训练数据重叠未经审核")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT_DIR / "real_baseline.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--comparison", action="store_true", help="plot an existing real_encoder comparison report")
    args = parser.parse_args()
    output = args.output or DEFAULT_OUTPUT_DIR / ("real_encoder_comparison.png" if args.comparison else "real_baseline.png")
    if output.resolve() == args.report.resolve():
        parser.error("figure must not overwrite the source report")
    writer = write_comparison_figure if args.comparison else write_figure
    writer(args.report, output)
    print(f"Saved figure to {output}")


if __name__ == "__main__":
    main()
