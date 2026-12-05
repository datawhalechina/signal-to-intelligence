# 7.3 多模态架构：编码器、接口与融合

**核心问题：** 模态编码器、投影器与语言模型怎样连接，跨模态信息在哪些位置交互？

**前置阅读：** [4.4 的 Decoder-only 架构](../04_transformer/04_architecture.md)与 [5.1 的逐步生成](../05_llm_basics/01_pretraining.md#tiny-attention-lm)。进入本节需能区分隐藏向量、词表概率与新生成的 token；7.2 的音频实验按任务选读。

本节追踪模型内部的张量与交互位置。输入怎样缩放、分块、采样以及计算 token 数，集中见 [7.4](03_high_resolution.md)；这些输入配置的设备开销进入第 8 章测量。

---

## 图像特征怎样进入语言模型的输入序列

以将视觉 token 接入语言模型输入序列的结构为例，生成路径包含：

```text
图像
  → 视觉预处理与 patch 划分
  → 视觉编码器
  → 投影或视觉 token 压缩
  → 与文本 token 组成序列
  → 语言模型生成输出
```

不同模型在视觉编码器、位置表示、动态分辨率、token 压缩和训练阶段上不同。具体实现应以锁定版本的配置和模型说明为准，而不是根据系列名称推断。

![多模态架构对比](../public/assets/ch07_architecture_comparison.png)

*图 7.3-1：固定输入网格与可变输入网格两种架构示意。从视觉编码器追踪到语言模型，查看维度转换、序列压缩与文本输入的汇合位置。*

## 输入网格与模型内部序列长度怎样交接

预处理把图像变成一个或多个视图及其 patch 网格，视觉编码器接收这些网格。模型还可以用空间合并或查询聚合减少送入语言模型的表示数量。两者分别控制输入几何与内部接口，实际数量由具体实现确定。7.4 给出网格与合并数量的估算方法。

## 投影与 token 压缩

<div class="concept-diagram" tabindex="0" role="region" aria-label="视觉位置数量与向量宽度的实际接口，可横向滚动">

![固定单图中视觉编码、空间合并、语言占位与条件生成的张量关系](../public/diagrams/ch07-visual-language-interface.svg)

</div>

[打开 SVG 原图](../public/diagrams/ch07-visual-language-interface.svg)

图中尺寸来自 [Qwen2.5-VL单图真实检查](../../projects/image_text_retrieval/GENERATION_INTERFACE.md)：960个视觉位置经接口变成240个2048维向量，并填入273位置的语言输入。33个其他位置包括提示和模板标记；视觉向量与语言输入对应位置逐元素一致。这个例子同时改变数量与维度，下面分别解释两条轴。

视觉编码器输出的特征维度通常与语言模型隐藏维度不同。逐 token 线性映射只改变每个向量的维度，不改变 token 数：

$$
V\in\mathbb R^{N_v\times d_v}
\quad\xrightarrow{W\in\mathbb R^{d_v\times d_{model}}}\quad
Z=VW\in\mathbb R^{N_v\times d_{model}}.
$$

逐 token MLP 同样可以改变特征维度而保留数量。减少数量则需要另外的分组、池化或查询聚合等操作：

$$
Z\in\mathbb R^{N_v\times d_{model}}
\quad\xrightarrow{g}\quad
\widetilde Z\in\mathbb R^{N'_v\times d_{model}},\qquad N'_v<N_v.
$$

具体模型可将数量和维度转换组合在一个模块中，但检查接口时应分别写出这两条轴。输出维度对上语言模型，只说明张量可以衔接；能否利用视觉内容还要靠训练与任务评价。主要取舍是：

- 在其余条件固定时，$N'_v$ 减小通常降低语言模型处理视觉序列的开销；编码器与接口模块的成本仍需分别计算；
- 压缩越强，小文字、坐标和局部目标越可能丢失；
- 投影容量越大，训练参数与过拟合风险也会变化。

## 文本解码器怎样读取独立视觉序列

另一种生成接口不直接拼接视觉与文本 token。本文的 [BLIP 图像描述实验](../../projects/image_text_retrieval/CAPTION_GENERATION.md)先产生视觉编码序列，再把它作为文本解码器交叉注意力的来源；解码器根据已生成文本逐步预测后继 token。可把文字位置理解为 Query、视觉序列提供相应 Key/Value，具体映射由模型学习。

这与 [4.4 的编码器—解码器](../04_transformer/04_architecture.md)呼应：编码器保留观测表示，解码器在条件信息上生成序列。BLIP 是固定的描述生成基线，不是本教程已训练的通用多模态大模型；模型接口见[固定版本官方说明](https://huggingface.co/docs/transformers/v4.53.2/en/model_doc/blip)。

## 多图与视频

多图输入需要显式保留图像边界和顺序，否则模型可能混淆“图 1”和“图 2”。视频还需要时间位置或帧顺序信息。

系统应记录每张图像的缩放、裁剪、帧采样和视觉 token 数。只记录原始分辨率不足以复现实验。

## 在输入、编码后或中间层交换跨模态信息

![多模态融合策略](../public/assets/ch07_fusion_strategies.png)

*图 7.3-2：按输入表示、中间表示、任务分数或决策的位置区分融合。中间融合以多层交互为例；晚期融合先得到各模态对同一任务的分数，再组合决策。*

| 方式 | 交互位置 | 主要限制 |
|---|---|---|
| 早期融合 | 输入表示或浅层即合并，再联合处理 | 需处理输入对齐；联合序列可能较长 |
| 晚期融合 | 各模态先形成任务分数或预测，再组合决策 | 需统一标签或输出含义，细粒度跨模态交互受限 |
| 中间融合 | 编码后的表示通过拼接、投影、查询或交叉注意力交互，再做任务预测 | 接口、训练方式和交互层数影响质量与成本 |

本节按“输入 → 模态编码 → 任务预测”定位交互位置。前面的 BLIP 先编码视觉，再让文本解码器读取视觉序列，属于这里的中间交互；“各自编码”本身不足以判断是否为晚期决策融合。比较方案时同时记录交互层数、实际序列长度、任务效果与测量开销，不能只凭早期／晚期名称判断成本。

### 两个温度传感器怎样按误差方差融合 {#sensor-fusion-and-attention}

传统传感器融合先规定“是否测量同一个量、误差多大”。设两个传感器测同一温度，读数为 $z_i=T+\epsilon_i$，误差无偏、相互独立，已知方差为 $r_i>0$。在线性无偏估计中，逆方差加权为

$$
\hat T=\sum_i a_i z_i,\qquad
a_i=\frac{1/r_i}{\sum_j1/r_j},\qquad
\operatorname{Var}(\hat T)=\frac1{\sum_j1/r_j}.
$$

下面的方差来自假设，不是对本次两个读数计算出的样本方差；读数单位为 ℃，误差方差单位为 ℃²：

```python
import numpy as np

def fuse_temperature(readings, variances):
    readings = np.asarray(readings, dtype=float)
    variances = np.asarray(variances, dtype=float)
    if (readings.ndim != 1 or readings.shape != variances.shape
            or np.isinf(readings).any() or not np.isfinite(variances).all()
            or (variances <= 0).any()):
        raise ValueError("use same-length readings and positive finite variances")
    available = ~np.isnan(readings)
    if not available.any():
        raise ValueError("no measurement available")
    precision = 1 / variances[available]
    weights = precision / precision.sum()
    return weights @ readings[available], 1 / precision.sum(), weights

fused_temperature = fuse_temperature([20., 24.], [1., 9.])
missing_temperature = fuse_temperature([20., np.nan], [1., 9.])
print("estimate / model variance / available weights:", fused_temperature)
print("second sensor missing:", missing_temperature)
```

两路可用时，权重为 0.9／0.1，估计为 20.4 ℃，模型给出的方差为 0.9 ℃²。第二路缺失时只使用第一路，估计为 20 ℃、方差为 1 ℃²；缺失读数不能填成 0 ℃参与平均。这些是给定误差模型的计算，不说明哪次实际测量更接近未知真值。相关误差需要完整协方差，传感器偏差和方差估计失准也要另行处理。

权重、估计方差与单位速查见[附录 A.9](../appendix/A_math_reference.md#sensor-fusion-reference)。

多模态融合借用的是“检查来源、可靠性、互补信息与缺失”的步骤。图像和文字往往不是对同一标量的独立测量，交叉注意力权重来自 Q/K 与任务训练，并非上述逆方差；Kalman 增益也依赖预测误差和观测模型，见[递推估计专题](../01_dsp/extensions/stochastic_processes.md#用-kalman-预测与校正估计隐状态)。接入模型时保留模态来源与可用性；缺失模态应按具体架构处理掩码或路由，再检查输出，而非填零后假定已正确融合。

## 案例：检查编码器与语言模型之间的序列接口

用一个 NumPy 例子分别改变维度与数量。输入和权重均为人工构造，没有图像编码或模型训练；相邻两项平均只用于展示数量变化，不代表某个真实模型的压缩模块。

```python
import numpy as np

visual = np.arange(32, dtype=float).reshape(8, 4) / 32
projection = np.arange(24, dtype=float).reshape(4, 6) / 24
projected = visual @ projection
compressed = projected.reshape(4, 2, 6).mean(axis=1)
assert projected.shape == (8, 6)
assert compressed.shape == (4, 6)
assert np.allclose(compressed[0], (projected[0] + projected[1]) / 2)
print("输入、映射、压缩后的形状", visual.shape, projected.shape, compressed.shape)
```

保存三组形状，再把每组 2 项改成 4 项平均，比较输出数量。均值不能保留组内所有差异，例如调换组内两项仍得到相同结果；若任务依赖组内顺序或细节，需要额外表示或其他接口。

数量预算图和 `qwen_vl_analysis.py` 的假设配置实验见 [7.4](03_high_resolution.md)。完成后，指出哪步改变特征维度、哪步减少位置数量，并用输出形状说明。

---

## 本节小结

- 多模态模型把视觉编码结果投影或压缩为语言模型可处理的 token。
- 逐 token 映射与序列压缩分别改变维度和数量，模型可以组合实现，但应分别核对。
- 模型质量必须在具体任务上评估，不能从分辨率或模型名称直接推断。

---

**下一节：** [7.4 高分辨率图像处理](03_high_resolution.md)
