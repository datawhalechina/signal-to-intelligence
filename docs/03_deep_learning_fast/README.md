# 第 3 章：深度学习快速通道

要分辨图里的条纹是横着还是竖着，可以先手写一个滤波器，也可以让网络从样本中学出一组卷积核。前两章给出了变换输入和更新参数的方法；到了这里，决定怎么提取特征的卷积核，也会和最后预测类别的权重一起训练。

换到一段随时间变化的信号，问题变成：当前判断该读哪几个采样点？局部卷积看附近，递推把过去压进状态，自注意力按内容决定从哪些位置取信息。这个问题把本章接到第 4 章。

![从 DSP 到 Transformer 的信息处理桥接](../public/diagrams/ch01-03-information-processing-bridge.svg)

*章节主图：卷积核从训练样本中学出来；计算时，卷积读附近输入，递推读上一步状态，注意力按当前输入决定各位置取多少信息。*

<a id="最低实践任务" name="最低实践任务"></a>

<a id="对照训练前后的卷积响应" name="对照训练前后的卷积响应"></a>

**动手入口：** [看同一张条纹图在训练前后点亮了哪些位置](02_cnn_essence.md#固定同一输入-比较训练前后的表示与预测)。

## 小节目录

**接第 4 章：** 读 3.1 → 3.2 → 3.5 → 3.6。

**学检测与分割：** 从 3.2 转到 3.3 → 3.4。

| 小节 | 要回答的问题 |
|---|---|
| **表示与序列主线** | |
| [3.1 为什么需要深度学习](01_why_deep_learning.md) | 特征与预测器怎样共同学习？ |
| [3.2 CNN 的局部计算与权重共享](02_cnn_essence.md) | 卷积核怎样更新，哪些计算与 DSP 滤波相似？ |
| [3.5 序列建模与一维信号](05_sequence_models_and_1d_signals.md) | 卷积窗口和递推状态分别让当前位置读到哪些信息？ |
| [3.6 Transformer 的长依赖路径与规模化条件](06_why_transformer_better.md) | 两个相距很远的位置交换信息要经过几步？序列变长后，计算量又怎样变？ |
| **视觉任务分支** | |
| [3.3 从分类到检测](03_yolo_detection.md) | 类别、目标分数与边界框怎样联合输出？ |
| [3.4 从框到掩码](04_image_segmentation.md) | 像素预测与视觉提示怎样形成区域？ |

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第3章-深度学习快速通道)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 继续研究的问题 | 入口 |
|---|---|
| 训练误差下降后，怎样区分表示能力、优化与泛化？ | [表示能力、优化与泛化](extensions/deep_learning_theory.md) |
| 哪些观测能求出相机位姿、深度和三维点？ | [从二维观测到三维空间](extensions/vision_geometry_and_3d.md) |

想继续读多模态，可先看 [3.6 怎样把网格特征变成视觉 token](06_why_transformer_better.md#从网格特征到视觉-token)，再按任务选：

- **图文检索：** [7.1](../07_multimodal_llm/01_vision_language.md) 讲图像和文字怎样匹配。
- **视觉生成：** [7.3](../07_multimodal_llm/03_multimodal_architecture.md) 讲视觉信息怎样接入语言模型；需要时回查[第 4 章的注意力](../04_transformer/README.md)和 [5.1 的逐步生成](../05_llm_basics/01_pretraining.md)。

想继续动手，可以选一个项目：

- [视觉检测](../../projects/vision_detection_comparison/README.md)：在同一批真实图片上比较 YOLO 与 DETR。
- [空间感知](../../projects/spatial_perception/README.md#最低实践任务)：用合成真值核对位姿和深度。
