"""Render saved classification evidence without loading a model."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .main import DEFAULT_REPORT, replay


def plot(report_path=DEFAULT_REPORT, output=Path('assets/ch06_prompt_real_comparison.png')):
    report = json.loads(Path(report_path).read_text())
    metrics = replay(report)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': [
            'Noto Sans CJK SC', 'Noto Sans CJK JP', 'Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
            'axes.unicode_minus': False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        x = np.arange(2)
        labels = ['零样本', '四条示例']
        accuracy = [metrics[m]['test']['accuracy'] for m in ('zero_shot', 'few_shot')]
        formats = [metrics[m]['test']['format_pass_rate'] for m in ('zero_shot', 'few_shot')]
        axes[0].bar(x-.18, accuracy, .36, label='分类正确率')
        axes[0].bar(x+.18, formats, .36, label='JSON 格式通过率')
        for i, value in enumerate(accuracy):
            axes[0].text(i-.18, value+.02, f'{round(value*16)}/16', ha='center')
        axes[0].set(xticks=x, xticklabels=labels, ylim=(0, 1.22), ylabel='比例', title='同一测试集，分别检查任务与格式')
        axes[0].legend(loc='upper center', fontsize=9)
        axes[1].axis('off')
        axes[1].set_title('保留改善、退化与共同错误')
        zero, few = report['outputs']['zero_shot']['test'], report['outputs']['few_shot']['test']
        from .main import parse_output
        changes = {'改善': 0, '退化': 0, '共同错误': 0, '共同正确': 0}
        for a, b in zip(zero, few):
            ac, bc = parse_output(a['raw_output']) == a['expected'], parse_output(b['raw_output']) == b['expected']
            key = '共同正确' if ac and bc else '共同错误' if not ac and not bc else '改善' if bc else '退化'
            changes[key] += 1
        axes[1].text(.1, .9, '\n\n'.join(f'{k}：{v} 条' for k,v in changes.items()), va='top', fontsize=12)
        axes[1].text(.1, .12, '按模板隔离：示例 4／开发 4／测试 16\n平衡小样本，不估计真实告警发生率\nschema 强约束未执行', fontsize=10)
        fig.suptitle('Qwen2.5-0.5B-Instruct：BGL 公开日志的提示对照')
        fig.tight_layout()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=130, bbox_inches='tight')
        plt.close(fig)
    return output


if __name__ == '__main__':
    print(plot())
