<!-- AUTO-GENERATED from README.md. Do not edit index.md directly. -->

# 第3章：深度学习快速通道

## 章节概览

本章不按模型出现时间讲“新方法替代旧方法”，而是比较四类信息处理方式：固定表示上的预测、局部卷积、状态递推和注意力聚合。重点是理解它们引入的结构假设、适用条件与计算代价。

![从 DSP 到 Transformer 的信息处理桥接](/diagrams/ch01-03-information-processing-bridge.svg)

*章节主图：从手工变换到可学习局部特征、递推状态和全局注意力的对照。箭头表示本教程的讲解顺序，不表示这些方法存在单向替代关系。*

## 本章的过渡作用：从特征工程到动态信息处理

第 1 章中的滤波器和第 2 章中的优化，分别回答了“如何提取结构”和“如何学习参数”。本章进一步说明：模型不必完全依赖人工设计的特征，而可以通过多层变换学习任务相关的表示。

```text
DSP：用已知结构设计或估计变换
CNN：用局部连接和权重共享处理网格数据
RNN：用状态递推处理有顺序的数据
Transformer：按输入内容聚合可见范围内的信息
```

这不是“旧算法被新算法替代”的简单故事。每一步都在改变信息处理的范围、表示方式和计算代价：CNN 偏向局部平移结构，RNN 偏向顺序状态，Transformer 则把关系建模变成可并行的动态加权聚合。第 4 章会把这种聚合机制写成注意力公式，第 5 章再说明它如何通过预测目标学习语言表示。

这一章把第 1 章的信号变换和第 2 章的参数优化合在同一个模型中，并为第 4 章的注意力计算提供对照基线。

## 视觉主线怎样连接到多模态

视觉内容在本章不是一组孤立任务。学习顺序从图像信号与局部表示出发，经检测和分割认识结构化输出，再用深度、位姿与多视图几何区分语义证据和空间证据。3.6 节进一步把网格特征改写为带位置的视觉 token，第 7 章再讨论这些表示如何与语言对齐。

这条路线的总图见 [3.6 的“从网格特征到视觉 token”](06_why_transformer_better.md#从网格特征到视觉-token)。其中的箭头表示教程推进顺序，不表示每个视觉语言模型都必须先运行检测、分割和三维重建。专用视觉模块可以作为工具或验证证据接入多模态系统，也可以独立使用。

## 本章中的编码器与解码器

第 1 章用 $\mathbf z=E(\mathbf x)$、$\hat{\mathbf y}=D(\mathbf z,\mathbf c)$ 建立了编码—解码的共同抽象。本章把其中的映射改为由数据和目标函数学习的 $E_\theta$ 与 $D_\phi$：CNN、RNN 和 Transformer 都可能承担编码器角色，空间恢复网络或序列生成网络则可能承担解码器角色。

“编码器—解码器”描述的是组件分工，不是固定网络名称。若模型只需输出类别、数值或检测框，编码表示可以直接连接任务头 $H(\mathbf z)$，不必为了形式完整而增加解码器。3.1 节将用一张图统一这三种出口，3.4 节再以图像分割说明为什么像素级输出需要空间解码路径。

本章重点关注：
- 什么时候固定特征足够，什么时候需要联合学习表示
- CNN 与滤波器组有哪些相似点和差异
- 分类、检测和分割的输出空间与评价指标如何变化
- 深度、位姿和三维结构为什么不能由二维语义结果直接替代
- RNN、1D CNN 和 Transformer 在序列建模上分别解决什么问题
- 图像怎样从网格特征变成带位置的视觉 token，并进入跨模态对齐
- 局部卷积、状态递推和注意力如何形成可比较的建模选择

## 小节目录

### 基础与视觉（3.1-3.4）

**3.1 为什么需要深度学习** — [📖 阅读](01_why_deep_learning.md)
- 从手工特征到自动表示学习，浅层模型的表达瓶颈

**3.2 CNN的局部计算与权重共享** — [📖 阅读](02_cnn_essence.md)
- 卷积神经网络与 DSP 滤波器的联系，可学习的局部特征提取

**3.3 从分类到检测：类别、目标分数与边界框** — [📖 阅读](03_yolo_detection.md)
- YOLO 如何联合预测类别、目标分数与边界框，NMS 又如何整理重复候选

**3.4 从框到掩码：像素级预测与提示驱动分割** — [📖 阅读](04_image_segmentation.md)
- 从语义与实例分割走向 SAM，并区分二维区域与三维空间信息

### 序列建模（3.5-3.6）

**3.5 序列建模与一维信号处理** — [📖 阅读](05_sequence_models_and_1d_signals.md)
- RNN、1D CNN 和状态空间模型如何处理时序信号

**3.6 Transformer 的长依赖路径与规模化条件** — [📖 阅读](06_why_transformer_better.md)
- 比较 Transformer、RNN 和 1D CNN 的依赖路径、并行条件与内存代价

## 核心问题

完成本章后，你应该能回答：

### 原理理解部分
1. 固定特征上的预测与联合表示学习有什么差异？
2. 编码器、解码器和任务头分别承担什么职责？
3. CNN 中的卷积核与 DSP 滤波器有哪些相似和不同？
4. 分类、目标检测和图像分割的输出及评价方式有什么差异？
5. 语义分割、深度估计和三维重建分别使用什么证据？
6. RNN、1D CNN 和 Transformer 分别适合什么样的序列问题？
7. 为什么 RNN 在长序列上容易遇到训练和并行化瓶颈？
8. 哪些结构与工程条件使 Transformer 适合规模化训练？

### 应用实践部分
9. 如何把手工特征工程切换成表示学习？
10. CNN 如何从分类扩展到检测与分割？
11. 如何用深度学习处理音频、传感器和时间序列？
12. 什么时候该从第 3 章过渡到第 4 章的 Transformer 视角？

## 本章学习闭环

1. 用章节主图比较手工变换、局部可学习特征、递推状态和全局注意力的处理范围；
2. 运行 `detection_segmentation_demo.py` 或 `sequence_models_1d_signal.py`，观察任务输出和建模假设；
3. 完成最低实践任务，说明模型结构改变了哪一种依赖关系；
4. 需要进入真实检测比较时，查看 [视觉目标检测方法对比项目](../../projects/vision_detection_comparison/README.md)；需要继续到深度、位姿和三维点时，查看[空间感知项目](../../projects/spatial_perception/README.md)。

## 最低实践任务

选择一个同时包含局部模式和长距离依赖的合成序列，运行或修改 MLP、1D CNN、RNN 的实验，比较它们保留信息的方式。完成标准：画出至少一组对比结果，并说明为什么局部卷积、递推状态和全局注意力适合不同的依赖结构。

## 代码实验

本章共有 **5 个代码脚本**，生成 **6 张图片**，覆盖深度学习从表示学习到视觉、序列建模的核心思想。

| 小节 | 脚本 | 生成图片 | 文档位置 |
|------|------|---------|---------|
| 3.1 为什么需要深度学习 | [`polynomial_vs_mlp.py`](../../code/ch03_deep_learning_fast/polynomial_vs_mlp.py) | `ch03_polynomial_vs_mlp.png` | [3.1](01_why_deep_learning.md) / [README](README.md) |
| 3.2 CNN 局部计算 | [`mnist_cnn.py`](../../code/ch03_deep_learning_fast/mnist_cnn.py) | `ch03_mnist_cnn.png` | [3.2](02_cnn_essence.md) / [README](README.md) |
| 3.3/3.4 检测与分割 | [`detection_segmentation_demo.py`](../../code/ch03_deep_learning_fast/detection_segmentation_demo.py) | `ch03_yolo_vs_segmentation.png` `ch03_segmentation_mask_overlay.png` | [3.3](03_yolo_detection.md) / [3.4](04_image_segmentation.md) |
| 3.5 序列建模 | [`rnn_structure.py`](../../code/ch03_deep_learning_fast/rnn_structure.py) | `ch03_rnn_structure.png` | [3.5](05_sequence_models_and_1d_signals.md) / [README](README.md) |
| 3.5 序列建模 | [`sequence_models_1d_signal.py`](../../code/ch03_deep_learning_fast/sequence_models_1d_signal.py) | `ch03_sequence_models.png` | [3.5](05_sequence_models_and_1d_signals.md) |

### 实验1：多项式拟合 vs MLP
- **文件：** [`code/ch03_deep_learning_fast/polynomial_vs_mlp.py`](../../code/ch03_deep_learning_fast/polynomial_vs_mlp.py)
- **内容：** 对比传统多项式拟合和神经网络的表达能力
- **运行：** `python code/ch03_deep_learning_fast/polynomial_vs_mlp.py`
- **输出：** 拟合曲线对比、误差分析、表达能力对比

![Polynomial vs MLP](/assets/ch03_polynomial_vs_mlp.png)

*图3.1：多项式拟合与 MLP 在当前数据和配置下的结果。该图用于比较两种函数表示方式，不代表 MLP 在所有回归问题上都更优。*

**代码文件：** [`code/ch03_deep_learning_fast/polynomial_vs_mlp.py`](../../code/ch03_deep_learning_fast/polynomial_vs_mlp.py)
**运行方式：** `python code/ch03_deep_learning_fast/polynomial_vs_mlp.py`

### 实验2：CNN结构与特征提取
- **文件：** [`code/ch03_deep_learning_fast/mnist_cnn.py`](../../code/ch03_deep_learning_fast/mnist_cnn.py)
- **内容：** 展示 CNN 如何计算多通道特征图并完成分类
- **运行：** `python code/ch03_deep_learning_fast/mnist_cnn.py`
- **输出：** CNN结构图、分类结果、特征提取过程

![MNIST CNN](/assets/ch03_mnist_cnn.png)

*图3.2：CNN 在手写数字识别中的结构示意，展示局部卷积、特征图与分类输出之间的关系。*

**代码文件：** [`code/ch03_deep_learning_fast/mnist_cnn.py`](../../code/ch03_deep_learning_fast/mnist_cnn.py)
**运行方式：** `python code/ch03_deep_learning_fast/mnist_cnn.py`

### 实验3：RNN结构与序列处理
- **文件：** [`code/ch03_deep_learning_fast/rnn_structure.py`](../../code/ch03_deep_learning_fast/rnn_structure.py)
- **内容：** 展示RNN如何处理序列数据以及隐状态如何随时间演化
- **运行：** `python code/ch03_deep_learning_fast/rnn_structure.py`
- **输出：** RNN结构图、隐状态演化、序列处理过程

![RNN Structure](/assets/ch03_rnn_structure.png)

*图3.5：RNN 的状态递推示意。循环连接使同一更新规则可以逐步处理序列；批处理方式和实现仍会影响可接受的序列长度。*

**代码文件：** [`code/ch03_deep_learning_fast/rnn_structure.py`](../../code/ch03_deep_learning_fast/rnn_structure.py)
**运行方式：** `python code/ch03_deep_learning_fast/rnn_structure.py`

### 实验4：目标检测与图像分割演示
- **文件：** [`code/ch03_deep_learning_fast/detection_segmentation_demo.py`](../../code/ch03_deep_learning_fast/detection_segmentation_demo.py)
- **内容：** 对比目标检测与图像分割的任务形式和输出差异
- **运行：** `python code/ch03_deep_learning_fast/detection_segmentation_demo.py`
- **输出：** 检测框示意、分割掩码示意、任务对比图

![YOLO vs Segmentation](/assets/ch03_yolo_vs_segmentation.png)

*图3.4：目标检测（边界框）与图像分割（像素级mask）的输出形式对比。*

**代码文件：** [`code/ch03_deep_learning_fast/detection_segmentation_demo.py`](../../code/ch03_deep_learning_fast/detection_segmentation_demo.py)
**运行方式：** `python code/ch03_deep_learning_fast/detection_segmentation_demo.py`

### 实验5：序列模型与一维信号处理
- **文件：** [`code/ch03_deep_learning_fast/sequence_models_1d_signal.py`](../../code/ch03_deep_learning_fast/sequence_models_1d_signal.py)
- **内容：** 对比1D CNN、RNN与Transformer风格模型在时序信号上的建模方式
- **运行：** `python code/ch03_deep_learning_fast/sequence_models_1d_signal.py`
- **输出：** 时序信号建模对比、局部模式/长期依赖分析、结构示意图

## 扩展内容

### 深度学习理论基础 — [📖 阅读](extensions/deep_learning_theory.md)
- 通用逼近定理：它说明什么，又不保证什么
- 偏差-方差权衡：过拟合与欠拟合的数学分析
- 表示学习：多层表示如何组合及复用中间计算
- CNN/RNN 的数学基础与 Transformer 的优势分析
- 推荐论文（LeNet、AlexNet、LSTM、Transformer、YOLO、U-Net）

### 从二维观测到三维空间 — [📖 阅读](extensions/vision_geometry_and_3d.md)
- 针孔相机、内外参与极线约束如何定义空间几何问题
- PnP、三角化、SfM、MVS 与 Bundle Adjustment 分别解决什么
- 单目、双目、多视图与主动深度使用哪些不同证据
- SAM 如何辅助对象级重建，以及它不能替代哪些几何模块

## 关键连接点

| 连接 | 可迁移的思想 | 需要保留的边界 |
|---|---|---|
| DSP → CNN | 都可用局部加权响应组成滤波器组 | CNN 的核由任务损失和数据共同确定，网络还包含非线性与通道混合 |
| 分类 / 检测 / 分割 | 都从输入表示产生任务输出 | 输出分别是类别、带位置的实例和像素标签，监督与指标不同 |
| 二维分割 → 三维重建 | 区域掩码可筛选重建对象和动态干扰 | 掩码不提供相机位姿、度量深度或跨视图对应 |
| 状态空间模型 → RNN | 都用状态递推描述序列 | 基础 RNN 通常是非线性、数据驱动的更新，不等同于经典线性系统 |
| CNN / RNN → Transformer | 都能处理序列 | 三者偏向局部邻域、递推状态和内容相关聚合，代价结构不同 |
| Transformer → LLM | 现代 LLM 多采用 Transformer | 能力还取决于训练目标、数据、优化、推理方式和评测 |

---

**下一步：** 阅读 [3.1 为什么需要深度学习](01_why_deep_learning.md)
