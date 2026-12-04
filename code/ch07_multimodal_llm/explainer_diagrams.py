"""
7.2/7.3 架构说明图生成脚本

生成：
  assets/ch07_architecture_comparison.png   LLaVA vs Qwen2.5-VL 架构对比
  assets/ch07_fusion_strategies.png         三种融合策略示意图
  assets/ch07_dynamic_resolution.png        动态分辨率处理示意图
  assets/ch07_image_tiling.png              图像分块+重叠示意图

运行方式：
    python code/ch07_multimodal_llm/explainer_diagrams.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_ARCH = Path("assets/ch07_architecture_comparison.png")
OUTPUT_FUSION = Path("assets/ch07_fusion_strategies.png")
OUTPUT_RESOLUTION = Path("assets/ch07_dynamic_resolution.png")
OUTPUT_TILING = Path("assets/ch07_image_tiling.png")


def box(ax, x, y, w, h, label, color, fontsize=9, label2=None):
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04",
        facecolor=color,
        edgecolor="#555555",
        linewidth=1.2,
    )
    ax.add_patch(rect)
    cy = y + h / 2 + (0.05 if label2 else 0)
    ax.text(x + w / 2, cy, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="white")
    if label2:
        ax.text(x + w / 2, y + h / 2 - 0.1, label2, ha="center", va="center", fontsize=7, color="white")


def arrow(ax, x1, y1, x2, y2, color="#444444"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1.4))


def build_architecture_comparison_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    fig.suptitle("视觉表示接入语言模型的两类接口", fontsize=14, fontweight="bold", y=0.97)

    colors = {
        "input": "#5c8ab8",
        "vit": "#6aaa64",
        "proj": "#e08b3a",
        "llm": "#9b5fa5",
        "output": "#c0392b",
    }

    ax = axes[0]
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title("固定输入网格", fontsize=12, fontweight="bold", color="#2c3e50", pad=8)
    items_l = [
        (1.2, 7.2, 1.6, 0.55, "图像输入\n（不同尺寸）", colors["input"], 8),
        (1.2, 6.2, 1.6, 0.55, "缩放／补齐", "#607d8b", 8),
        (1.2, 5.0, 1.6, 0.65, "视觉编码器", colors["vit"], 9),
        (1.2, 3.9, 1.6, 0.55, "投影", colors["proj"], 9),
        (1.2, 2.6, 1.6, 0.65, "语言模型", colors["llm"], 9),
        (1.2, 1.5, 1.6, 0.55, "文本输出", colors["output"], 9),
    ]
    for x, y, w, h, lbl, c, fs in items_l:
        box(ax, x, y, w, h, lbl, c, fs)
    for i in range(len(items_l) - 1):
        _, y1, _, _, _, _, _ = items_l[i]
        _, y2, _, _, _, _, _ = items_l[i + 1]
        arrow(ax, 2.0, y1, 2.0, y2 + items_l[i + 1][3])
    box(ax, 0.05, 5.0, 1.0, 0.55, "文本\n输入", colors["input"], 8)
    arrow(ax, 0.55, 5.0, 0.55, 2.925)
    ax.annotate("", xy=(1.2, 2.925), xytext=(0.55, 2.925), arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))
    ax.text(
        0.1,
        0.3,
        "单个缩放图像视图\n视觉序列与文本组合\n核对图块数量与向量维度",
        fontsize=7.5,
        color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdecea", edgecolor="#e74c3c", alpha=0.9),
    )

    ax = axes[1]
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title("可变输入网格", fontsize=12, fontweight="bold", color="#2c3e50", pad=8)
    for xi, lbl in [(0.2, "图像 1"), (1.05, "图像 2"), (1.9, "图像 N")]:
        box(ax, xi, 7.3, 0.75, 0.45, lbl, colors["input"], 8)
        arrow(ax, xi + 0.375, 7.3, xi + 0.375, 6.85)
    ax.text(1.325, 7.15, "···", fontsize=14, ha="center", va="center", color="#555")
    box(ax, 0.1, 6.15, 2.4, 0.6, "输入预处理", "#607d8b", 9, "缩放、补齐或选择视图")
    box(ax, 0.1, 5.05, 2.4, 0.65, "视觉编码器", colors["vit"], 9, "带位置的图块序列")
    box(ax, 0.1, 3.95, 2.4, 0.65, "投影／压缩", colors["proj"], 9, "N x d_visual → N' x d_model")
    box(ax, 2.65, 5.05, 1.5, 0.65, "文本输入\n＋系统提示", colors["input"], 8)
    box(ax, 0.1, 2.65, 4.05, 0.75, "语言模型", colors["llm"], 10, "视觉序列＋文本序列")
    box(ax, 0.1, 1.5, 4.05, 0.6, "文本输出", colors["output"], 9)
    arrow(ax, 1.3, 6.15, 1.3, 5.7)
    arrow(ax, 1.3, 5.05, 1.3, 4.6)
    arrow(ax, 1.3, 3.95, 1.3, 3.4)
    arrow(ax, 3.4, 5.05, 3.4, 3.4)
    arrow(ax, 2.125, 2.65, 2.125, 2.1)
    ax.text(
        0.05,
        0.3,
        "记录视图边界与位置\n核对序列长度与向量维度\n固定输入，评价任务质量",
        fontsize=7.5,
        color="#1a7a1a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaea", edgecolor="#2ecc71", alpha=0.9),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def build_fusion_strategies_figure():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
    fig.suptitle("多模态融合的位置与信息路径", fontsize=13, fontweight="bold", y=0.98)

    colors = {"img": "#5c8ab8", "txt": "#e08b3a", "fused": "#9b5fa5", "out": "#c0392b", "enc": "#6aaa64", "cross": "#2980b9"}
    panels = [
        ("早期融合", "#fdecea", "#e74c3c", "较早建立跨模态交互\n计算量随联合序列长度增加", "#c0392b"),
        ("后期融合", "#eafaea", "#2ecc71", "分别编码后组合表示\n组合前缺少跨模态交互", "#1a7a1a"),
        ("多层交互示意", "#eaf2fb", "#3498db", "在多个层次交换信息\n质量与开销需分别测量", "#154360"),
    ]

    for ax, (title, bg, bord, note, nc) in zip(axes, panels):
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 8)
        ax.axis("off")
        ax.set_facecolor(bg)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax.add_patch(mpatches.FancyBboxPatch((0, 0), 3, 8, boxstyle="square,pad=0", facecolor=bg, edgecolor=bord, linewidth=2))

    ax = axes[0]
    note, nc = panels[0][3:]
    box(ax, 0.2, 6.8, 0.9, 0.6, "图像", colors["img"], 9)
    box(ax, 1.9, 6.8, 0.9, 0.6, "文本", colors["txt"], 9)
    arrow(ax, 0.65, 6.8, 1.0, 6.05)
    arrow(ax, 2.35, 6.8, 2.0, 6.05)
    box(ax, 0.7, 5.35, 1.6, 0.6, "拼接＋联合\n自注意力", colors["fused"], 8)
    arrow(ax, 1.5, 5.35, 1.5, 4.75)
    box(ax, 0.7, 4.1, 1.6, 0.6, "联合编码", colors["fused"], 8)
    arrow(ax, 1.5, 4.1, 1.5, 3.5)
    box(ax, 0.7, 2.85, 1.6, 0.6, "语言模型", colors["out"], 9)
    arrow(ax, 1.5, 2.85, 1.5, 2.25)
    box(ax, 0.7, 1.6, 1.6, 0.55, "输出", colors["out"], 9)
    ax.text(0.1, 0.2, note, fontsize=7.5, color=nc, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
    ax.text(1.5, 0.95, "O((N_img+N_txt)²·d)", ha="center", fontsize=7, color="#c0392b", style="italic")

    ax = axes[1]
    note, nc = panels[1][3:]
    box(ax, 0.1, 6.8, 1.1, 0.6, "图像", colors["img"], 9)
    box(ax, 1.8, 6.8, 1.1, 0.6, "文本", colors["txt"], 9)
    arrow(ax, 0.65, 6.8, 0.65, 6.2)
    arrow(ax, 2.35, 6.8, 2.35, 6.2)
    box(ax, 0.1, 5.5, 1.1, 0.6, "图像\n编码器", colors["enc"], 8)
    box(ax, 1.8, 5.5, 1.1, 0.6, "文本\n编码器", colors["enc"], 8)
    arrow(ax, 0.65, 5.5, 0.65, 4.9)
    arrow(ax, 2.35, 5.5, 2.35, 4.9)
    box(ax, 0.1, 4.2, 1.1, 0.6, "图像特征", colors["img"], 9)
    box(ax, 1.8, 4.2, 1.1, 0.6, "文本特征", colors["txt"], 9)
    arrow(ax, 0.65, 4.2, 1.2, 3.6)
    arrow(ax, 2.35, 4.2, 1.8, 3.6)
    box(ax, 0.7, 2.9, 1.6, 0.6, "后期拼接\n／投影", colors["fused"], 8)
    arrow(ax, 1.5, 2.9, 1.5, 2.3)
    box(ax, 0.7, 1.6, 1.6, 0.55, "输出", colors["out"], 9)
    ax.text(0.1, 0.2, note, fontsize=7.5, color=nc, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
    ax.text(1.5, 0.95, "O(N_img²) + O(N_txt²)", ha="center", fontsize=7, color="#1a7a1a", style="italic")

    ax = axes[2]
    note, nc = panels[2][3:]
    box(ax, 0.1, 7.1, 0.95, 0.55, "图像", colors["img"], 9)
    box(ax, 1.95, 7.1, 0.95, 0.55, "文本", colors["txt"], 9)
    arrow(ax, 0.575, 7.1, 0.575, 6.55)
    arrow(ax, 2.425, 7.1, 2.425, 6.55)
    box(ax, 0.1, 5.9, 0.95, 0.55, "ViT\n编码器", colors["enc"], 8)
    box(ax, 1.95, 5.9, 0.95, 0.55, "文本\n编码器", colors["enc"], 8)
    arrow(ax, 0.575, 5.9, 0.575, 5.35)
    box(ax, 0.1, 4.75, 2.8, 0.5, "交叉注意力层 1（视觉 ↔ 文本）", colors["cross"], 8)
    arrow(ax, 1.5, 4.75, 1.5, 4.2)
    box(ax, 0.1, 3.55, 2.8, 0.5, "交叉注意力层 2（继续交互）", colors["fused"], 8)
    arrow(ax, 1.5, 3.55, 1.5, 3.0)
    box(ax, 0.1, 2.3, 2.8, 0.6, "LLM 层（输出预测）", colors["out"], 9)
    arrow(ax, 1.5, 2.3, 1.5, 1.75)
    box(ax, 0.1, 1.05, 2.8, 0.55, "输出", colors["out"], 9)
    ax.text(2.425, 5.35, "→", ha="center", va="center", fontsize=14, color=colors["cross"])
    ax.text(0.1, 0.1, note, fontsize=7.5, color=nc, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def build_dynamic_resolution_figure():
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    fig.suptitle("不同宽高比图像的缩放示意", fontsize=13, fontweight="bold", y=0.99)

    cases = [
        ("横向图像\n2048×1024", 2048, 1024, "#5c8ab8", "缩放至 1024×512\n（保持宽高比）"),
        ("方形图像\n1024×1024", 1024, 1024, "#6aaa64", "保留 1024×1024\n（无需缩放）"),
        ("纵向图像\n512×2048", 512, 2048, "#e08b3a", "缩放至 256×1024\n（保持宽高比）"),
    ]

    max_dim = 2048
    for col, (title, w, h, color, note) in enumerate(cases):
        ax_in = axes[0][col]
        ax_in.set_xlim(0, max_dim)
        ax_in.set_ylim(0, max_dim)
        ax_in.set_aspect("equal")
        ax_in.axis("off")
        ax_in.set_title(f"输入：{title}", fontsize=9, fontweight="bold", color="#333")
        ox = (max_dim - w) / 2
        oy = (max_dim - h) / 2
        ax_in.add_patch(
            mpatches.FancyBboxPatch(
                (ox, oy),
                w,
                h,
                boxstyle="round,pad=30",
                facecolor=color,
                edgecolor="#333",
                linewidth=2,
                alpha=0.85,
            )
        )
        ax_in.text(max_dim / 2, max_dim / 2, f"{w}×{h}", ha="center", va="center", fontsize=11, fontweight="bold", color="white", rotation=90 if w < h else 0)
        ax_in.annotate("", xy=(ox + w, oy - 80), xytext=(ox, oy - 80), arrowprops=dict(arrowstyle="<->", color="#333", lw=1.2))
        ax_in.text(max_dim / 2, oy - 180, f"w={w}", ha="center", fontsize=8, color="#333")

        ax_out = axes[1][col]
        ax_out.set_xlim(0, max_dim)
        ax_out.set_ylim(0, max_dim)
        ax_out.set_aspect("equal")
        ax_out.axis("off")
        ax_out.set_title(f"输出：{note}", fontsize=8.5, color="#1a5276")

        if w > h:
            ow, oh = 1024, int(1024 * h / w)
        elif h > w:
            oh, ow = 1024, int(1024 * w / h)
        else:
            ow = oh = 1024

        ox2 = (max_dim - ow) / 2
        oy2 = (max_dim - oh) / 2
        ax_out.add_patch(
            mpatches.FancyBboxPatch(
                (ox2, oy2),
                ow,
                oh,
                boxstyle="round,pad=30",
                facecolor=color,
                edgecolor="#1a5276",
                linewidth=2.5,
                alpha=0.95,
            )
        )
        ax_out.text(max_dim / 2, max_dim / 2, f"{ow}×{oh}", ha="center", va="center", fontsize=11, fontweight="bold", color="white", rotation=90 if ow < oh else 0)

    plt.subplots_adjust(hspace=0.35)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def build_image_tiling_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("图像分块：块大小 512，步长 256，重叠 50%", fontsize=12, fontweight="bold")

    IMG = 2048
    TILE = 512
    STRIDE = 256
    n = (IMG - TILE) // STRIDE + 1
    cmap_tile = plt.cm.tab20

    ax = axes[0]
    ax.set_xlim(-50, IMG + 100)
    ax.set_ylim(-420, IMG + 50)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"2048×2048 图像 → {n}×{n}={n*n} 个图块\n（图块 512×512，步长 256，重叠 50%）", fontsize=9, pad=8)
    ax.add_patch(mpatches.Rectangle((0, 0), IMG, IMG, linewidth=2, edgecolor="#333", facecolor="#f5f5f5"))
    for ri in range(n):
        for ci in range(n):
            x0 = ci * STRIDE
            y0 = ri * STRIDE
            color_idx = (ri * n + ci) % 20
            ax.add_patch(
                mpatches.Rectangle(
                    (x0, y0),
                    TILE,
                    TILE,
                    linewidth=0.8,
                    edgecolor=cmap_tile(color_idx),
                    facecolor=cmap_tile(color_idx),
                    alpha=0.25,
                )
            )
    ax.add_patch(mpatches.Rectangle((0, 0), TILE, TILE, linewidth=2.5, edgecolor="#e74c3c", facecolor="#e74c3c", alpha=0.15))
    ax.add_patch(mpatches.Rectangle((STRIDE, 0), TILE, TILE, linewidth=2.5, edgecolor="#2980b9", facecolor="#2980b9", alpha=0.15))
    ax.text(STRIDE / 2, 70, "图块 1", ha="center", fontsize=8, color="#c0392b", fontweight="bold")
    ax.text(TILE + STRIDE / 2, 70, "图块 2", ha="center", fontsize=8, color="#1a5276", fontweight="bold")
    ax.add_patch(mpatches.Rectangle((STRIDE, 0), TILE - STRIDE, TILE, linewidth=2, edgecolor="#8e44ad", facecolor="#8e44ad", alpha=0.35))
    ax.text(STRIDE + (TILE - STRIDE) / 2, TILE / 2, "重叠区域\n(50%)", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    ax.annotate("", xy=(TILE, -80), xytext=(0, -80), arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.5))
    ax.text(TILE / 2, -160, "512 像素（图块）", ha="center", fontsize=8, color="#c0392b")
    ax.annotate("", xy=(STRIDE, -240), xytext=(0, -240), arrowprops=dict(arrowstyle="<->", color="#555", lw=1.2))
    ax.text(STRIDE / 2, -320, f"步长={STRIDE}", ha="center", fontsize=8, color="#555")
    for i in range(n + 1):
        ax.plot([i * STRIDE, i * STRIDE], [0, IMG], color="gray", linewidth=0.4, alpha=0.5)
        ax.plot([0, IMG], [i * STRIDE, i * STRIDE], color="gray", linewidth=0.4, alpha=0.5)
    ax.text(IMG / 2, IMG + 30, f"图块总数：{n}×{n} = {n*n}", ha="center", fontsize=9, color="#1a5276", fontweight="bold")

    ax2 = axes[1]
    ax2.set_xlim(0, 5)
    ax2.set_ylim(0, 8)
    ax2.axis("off")
    ax2.set_title("图块数量计算", fontsize=10, fontweight="bold", pad=8)
    lines_txt = [
        (7.2, "计算公式：", 11, "bold", "#2c3e50"),
        (6.65, r"$n = \lceil (W - tile) / stride \rceil + 1$", 10, "normal", "#2980b9"),
        (6.1, r"$= \lceil (2048 - 512) / 256 \rceil + 1$", 10, "normal", "#555"),
        (5.55, r"$= \lceil 6 \rceil + 1 = 7$（每边）", 10, "normal", "#555"),
        (5.0, "总计 7 × 7 = 49 个图块", 11, "bold", "#c0392b"),
    ]
    for y, txt, fs, fw, color in lines_txt:
        ax2.text(0.3, y, txt, fontsize=fs, fontweight=fw, color=color, va="center")
    info = [
        (3.6, "#eafaea", "#2ecc71", "相邻图块的重叠区域", "• 相邻图块重叠 256 像素\n• 保存图块坐标以便拼接\n• 比较边界区域的预测"),
        (1.7, "#fdecea", "#e74c3c", "待处理的图块输入", f"• {n*n} 个 512 × 512 图块\n• 批处理影响时间与内存\n• 在目标硬件上测量延迟"),
    ]
    for y, fc, ec, title, body in info:
        ax2.add_patch(mpatches.FancyBboxPatch((0.1, y - 0.8), 4.8, 1.5, boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec, linewidth=1.5))
        ax2.text(0.3, y + 0.45, title, fontsize=9, fontweight="bold", color=ec)
        ax2.text(0.3, y - 0.45, body, fontsize=8, color="#333", va="center")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def run_experiment():
    return {
        "outputs": [OUTPUT_ARCH, OUTPUT_FUSION, OUTPUT_RESOLUTION, OUTPUT_TILING],
    }


def plot_results(result, output_arch=OUTPUT_ARCH, output_fusion=OUTPUT_FUSION, output_resolution=OUTPUT_RESOLUTION, output_tiling=OUTPUT_TILING):
    outputs = {
        "architecture": Path(output_arch),
        "fusion": Path(output_fusion),
        "resolution": Path(output_resolution),
        "tiling": Path(output_tiling),
    }

    fig = build_architecture_comparison_figure()
    outputs["architecture"].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outputs["architecture"], dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outputs['architecture']}")

    fig = build_fusion_strategies_figure()
    fig.savefig(outputs["fusion"], dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outputs['fusion']}")

    fig = build_dynamic_resolution_figure()
    fig.savefig(outputs["resolution"], dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outputs['resolution']}")

    fig = build_image_tiling_figure()
    fig.savefig(outputs["tiling"], dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outputs['tiling']}")

    return outputs


def main():
    result = run_experiment()
    plot_results(result)
    print("\nAll 4 diagrams generated successfully.")


if __name__ == "__main__":
    main()
