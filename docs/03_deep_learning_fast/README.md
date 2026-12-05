# 第 3 章：深度学习快速通道

第 1 章结合信号变换与参数估计，第 2 章组织模型、目标、更新和验证，本章进一步把中间特征与预测器放进同一任务损失中训练。通过图像与一维信号，比较局部卷积、状态递推和内容相关注意力怎样组合输入。

![从 DSP 到 Transformer 的信息处理桥接](/diagrams/ch01-03-information-processing-bridge.svg)

*章节主图：按讲解顺序对照信号变换与参数估计、可学习局部特征、递推状态和按内容聚合的注意力。*

## 小节目录

先读 3.1—3.2 的表示学习与卷积，再比较视觉任务的输出；沿 3.5—3.6 进入第 4 章注意力计算。编码器、解码器与任务头在 3.1 定义，分割的解码过程在 3.4 展开。

| 小节 | 要回答的问题 |
|---|---|
| [3.1 为什么需要深度学习](01_why_deep_learning.md) | 特征与预测器怎样共同学习？ |
| [3.2 CNN 的局部计算与权重共享](02_cnn_essence.md) | 卷积核怎样更新，哪些计算与 DSP 滤波相似？ |
| [3.3 从分类到检测](03_yolo_detection.md) | 类别、目标分数与边界框怎样联合输出？ |
| [3.4 从框到掩码](04_image_segmentation.md) | 像素预测与视觉提示怎样形成区域？ |
| [3.5 序列建模与一维信号](05_sequence_models_and_1d_signals.md) | 局部邻域与递推状态怎样利用历史？ |
| [3.6 Transformer 的依赖路径与规模化条件](06_why_transformer_better.md) | 内容相关聚合怎样改变信息路径与计算代价？ |

视觉如何接到多模态，见 [3.6 的视觉学习主线](06_why_transformer_better.md#从网格特征到视觉-token)：视觉 token 与文本匹配进入第 7 章，深度、位姿与三维点则由几何专题继续展开。

## 最低实践任务

```bash
python code/ch03_deep_learning_fast/mnist_cnn.py
```

在合成条纹图像上训练卷积核和分类层。保存同一测试图像在训练前后的卷积核、ReLU 特征图与类别概率，记录参数变化量、训练和测试交叉熵及准确率。数据、图表和解释见 [3.2](02_cnn_essence.md)。

说明输入保持不变时，中间响应为何改变；再用 `--learning-rate` 指定另一学习率，观察训练是否充分。学习率比较使用训练记录，测试结果只用于报告。按需继续运行 `sequence_models_1d_signal.py` 比较未训练的聚合结构与因果可见范围，两类实验分别解释学习与前向计算。

## 代码实验

| 小节 | 入口 | 观察内容 |
|---|---|---|
| 3.1 | [`polynomial_vs_mlp.py`](../../code/ch03_deep_learning_fast/polynomial_vs_mlp.py) | 拟合曲线、训练与测试误差 |
| 3.2 | [`mnist_cnn.py`](../../code/ch03_deep_learning_fast/mnist_cnn.py) | 十类合成条纹上的卷积核与分类层训练；数据为合成图像 |
| 3.3—3.4 | [`detection_segmentation_demo.py`](../../code/ch03_deep_learning_fast/detection_segmentation_demo.py) | 同一合成图像上的框与像素掩码 |
| 3.5 | [`rnn_structure.py`](../../code/ch03_deep_learning_fast/rnn_structure.py) | 状态递推结构 |
| 3.5 | [`sequence_models_1d_signal.py`](../../code/ch03_deep_learning_fast/sequence_models_1d_signal.py) | 四类聚合及因果可见范围 |

实验图片与分析见对应正文；依赖和完整输出清单见[代码运行指南](../appendix/C_code_guide.md)。

## 专题阅读

| 继续研究的问题 | 入口 |
|---|---|
| 逼近能力、表示学习与训练泛化怎样区分 | [深度学习理论](extensions/deep_learning_theory.md) |
| PnP、深度与多视图重建分别使用哪些观测 | [二维观测到三维空间](extensions/vision_geometry_and_3d.md) |
| YOLO 与 DETR 在真实图像上的结果和延迟怎样比较 | [视觉检测项目](../../projects/vision_detection_comparison/README.md) |
| 位姿、三角化和深度误差怎样测量 | [空间感知项目](../../projects/spatial_perception/README.md) |
