"""Plot the saved measured CLIP input-budget report without loading a model."""

import json
from pathlib import Path

from .input_budget import CONDITIONS, REFERENCE, read_summary

OUTPUT = Path(__file__).resolve().parents[2] / 'assets/ch07_clip_input_budget.png'


def plot_report(report, output_path=OUTPUT):
    import matplotlib.pyplot as plt
    import numpy as np

    summary = read_summary(report)
    names = list(CONDITIONS)
    labels = ['原生224\n50位置', '实际160\n26位置', '实际96\n10位置', '96放回224\n50位置']
    with plt.rc_context({'font.family': 'sans-serif',
                         'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans'],
                         'axes.unicode_minus': False}):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True)
        x = np.arange(4)
        for offset, direction, label in [(-.18, 'image_to_text', '图→文'), (.18, 'text_to_image', '文→图')]:
            values = [summary[n]['metrics'][direction]['recall_at_1'] for n in names]
            bars = axes[0].bar(x+offset, values, width=.35, label=label)
            axes[0].bar_label(bars, fmt='%.3f', fontsize=9)
        axes[0].set(title='同一图库的标注首位命中', ylabel='Recall@1', ylim=(0, 1.1))
        axes[0].legend(loc='lower left')
        for ax, values, title, ylabel, fmt in [
            (axes[1], [summary[n]['latency']['median_seconds']*1000 for n in names],
             '预热后视觉前向中位耗时', '毫秒（不含预处理）', '%.1f'),
            (axes[2], [summary[n]['memory_after_measure']['VmRSS_bytes']/2**20 for n in names],
             '测量后进程 RSS，并非输入张量大小', 'MiB（包含模型与运行时）', '%.1f'),
        ]:
            bars = ax.bar(x, values, color=['#2563eb', '#0d9488', '#d97706', '#7c3aed'])
            ax.bar_label(bars, fmt=fmt, fontsize=9)
            ax.set(title=title, ylabel=ylabel, ylim=(0, max(values)*1.15))
        for ax in axes:
            ax.set_xticks(x, labels, fontsize=9)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
        fig.suptitle('固定 CLIP：输入细节、实际编码位置与质量／资源', fontsize=16)
        fig.supxlabel('50图／250描述；每组150次视觉前向，独立图片仍为50；位置含CLS；CPU float32，非生成或端侧成绩', fontsize=10)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
    return output_path


if __name__ == '__main__':
    print(plot_report(json.loads(REFERENCE.read_text())))
