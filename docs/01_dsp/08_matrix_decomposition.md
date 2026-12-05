# 1.8 矩阵分解应用

**核心问题：** 如何用矩阵分解方法解决信号处理问题？

---

## 矩阵分解基础

### 奇异值分解（Singular Value Decomposition, SVD）

**定义：** 任何矩阵都可以分解为三个矩阵的乘积。

$$\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^H$$

其中：
- $\mathbf{U}$：$m \times m$ 酉矩阵（左奇异向量）
- $\boldsymbol{\Sigma}$：$m \times n$ 对角矩阵（奇异值）
- $\mathbf{V}^H$：$n \times n$ 酉矩阵的共轭转置（右奇异向量）

**奇异值：** $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r > 0$

**秩：** $\text{rank}(\mathbf{A}) = r$（非零奇异值的个数）

### 特征值分解（Eigenvalue Decomposition, EVD）

**定义：** 在复数域上，方阵 $\mathbf A$ 总存在特征值，但只有当它有一组完备的线性无关特征向量、即可以对角化时，才能写成

$$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^{-1}$$

其中：
- $\mathbf{Q}$：特征向量矩阵
- $\boldsymbol{\Lambda}$：特征值对角矩阵

**对于Hermitian矩阵：** $\mathbf{A} = \mathbf{A}^H$

$$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^H$$

其中 $\mathbf{Q}$ 是酉矩阵。

### QR分解

本段选读：QR 常用于数值求解；本章通向表示学习的主要计算使用 SVD、协方差与 PCA。

**定义：** 对 $m\geq n$ 的矩阵，约化 QR 分解可写成具有标准正交列的矩阵与上三角矩阵的乘积。

$$\mathbf{A} = \mathbf{Q} \mathbf{R}$$

其中：
- $\mathbf{Q}$：$m \times n$、满足 $\mathbf Q^{\mathsf H}\mathbf Q=\mathbf I$ 的矩阵
- $\mathbf{R}$：$n \times n$ 上三角矩阵

**应用：** 数值稳定的最小二乘求解。

---

## 信号处理中的矩阵表示

### 数据矩阵

**问题：** 如何用矩阵表示信号？

**方法1：向量表示**
$$\mathbf{x} = [x[0], x[1], \ldots, x[N-1]]^T$$

**方法2：Hankel矩阵**
$$\mathbf{H} = \begin{bmatrix}
x[0] & x[1] & \cdots & x[M-1] \\
x[1] & x[2] & \cdots & x[M] \\
\vdots & \vdots & \ddots & \vdots \\
x[N-M] & x[N-M+1] & \cdots & x[N-1]
\end{bmatrix}$$

**用途：** 将一维信号转换为二维矩阵，便于矩阵分解。

### 协方差矩阵

**定义：** 对随机向量 $\mathbf x$，协方差矩阵必须先减去均值 $\boldsymbol\mu=\mathbb E[\mathbf x]$：

$$
\mathbf C
=\mathbb E[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^{\mathsf H}].
$$

$\mathbf R=\mathbb E[\mathbf x\mathbf x^{\mathsf H}]$ 是未中心化二阶矩；仅在 $\boldsymbol\mu=\mathbf0$ 时与协方差相同。

**样本协方差矩阵：** 对 $N$ 个随机向量样本 $\mathbf x_n$，一种无偏估计为

$$
\widehat{\mathbf C}
=\frac1{N-1}\sum_{n=1}^{N}
(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^{\mathsf H}.
$$

部分信号处理实现使用 $1/N$ 的有偏估计，应在实验中说明归一化约定。

**性质：**
- Hermitian矩阵：$\mathbf{C} = \mathbf{C}^{\mathsf H}$
- 半正定：所有特征值 $\geq 0$
- 对协方差矩阵，特征值表示数据沿对应特征向量方向的方差

---

## 子空间方法

### 信号子空间和噪声子空间

**问题：** 给定多次或滑窗观测构成的协方差矩阵，何时可以利用其特征结构区分信号模型与噪声？

**方法：** 在信号由低维子空间生成、噪声近似空间白噪声且协方差估计足够准确等条件下，对协方差矩阵进行 EVD。

$$\mathbf{R} = \mathbf{Q}_s \boldsymbol{\Lambda}_s \mathbf{Q}_s^H + \mathbf{Q}_w \boldsymbol{\Lambda}_w \mathbf{Q}_w^H$$

其中：
- $\mathbf{Q}_s$：按模型阶数选出的信号子空间
- $\mathbf{Q}_w$：其正交补空间；在白噪声模型下，对应接近噪声底的特征值

**关键性质：** Hermitian 协方差矩阵的不同特征子空间正交；能否把它们解释为信号与噪声，取决于上述数据模型和模型阶数。

$$\mathbf{Q}_s^H \mathbf{Q}_w = 0$$

### 频率估计的深入入口

若任务是分辨多个接近频率，进入 [MUSIC 与 ESPRIT 专题](extensions/subspace_frequency_estimation.md)。它们额外需要信号阶数和观测结构假设；主线继续用 PCA 与低秩近似观察压缩保留了什么。

---

## 主成分分析（Principal Component Analysis, PCA）

### 原理

**问题：** 如何从高维数据中提取主要特征？

**方法：** 找到方差最大的方向。

**步骤：**

1. **中心化数据**
   $$\mathbf{X}_c = \mathbf{X} - \bar{\mathbf{X}}$$

2. **计算协方差矩阵**
   $$\mathbf{C} = \frac{1}{N} \mathbf{X}_c^T \mathbf{X}_c$$

3. **EVD分解**
   $$\mathbf{C} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^T$$

4. **选择主成分**
   选择特征值最大的 $K$ 个特征向量

5. **降维**
   $$\mathbf{Y} = \mathbf{X}_c \mathbf{Q}_{[:,\,1:K]}$$

   这里 $\mathbf Q_{[:,\,1:K]}$ 表示按数学编号取前 $K$ 个特征向量；若使用 Python，则对应切片通常是 `Q[:, :K]`。

### 在信号处理中的应用

**1. 信号去噪**

**适用假设：** 有用结构主要位于高方差的低维子空间，而噪声在这些方向之外贡献较多能量。若目标信号本身方差很小，或噪声具有强相关结构，PCA 可能删除有用成分。

**方法：**
- 对信号进行PCA
- 保留主要的主成分
- 在验证重构误差或下游指标后，丢弃选定的小方差成分
- 重构信号

**2. 特征提取**

**应用：** 从复杂信号中提取关键特征。

**例子：**
- 语音识别：从语谱图提取主要特征
- 人脸识别：从人脸图像提取特征脸（eigenfaces）
- 心电图分析：提取心跳的主要特征

PCA 和 SVD 可用于降维与低秩近似；MFCC 使用频带能量、对数与倒谱变换描述音频，HOG 汇总局部梯度方向，SIFT 则包含局部关键点及其描述。后面三者不能统一归为同一种滤波器组方法。比较这些表示时，先检查保留的频率、方向或局部结构，再与根据任务损失学习的神经网络表示对照，详见 [第3章深度学习基础](../03_deep_learning_fast/02_cnn_essence.md)。

下面的示例从 200 个合成图像块计算 PCA，并按公式生成八个方向的 Gabor 滤波器，用来比较两种基函数的纹理；脚本没有训练 CNN。可学习卷积核的训练过程见 [3.2 CNN 实验](../03_deep_learning_fast/02_cnn_essence.md)。

![PCA 主方向与公式生成的 Gabor 滤波器](/assets/ch01_feature_extraction.png)

*图1.8b：上行为合成图像块的 PCA 主方向，中行为公式生成的不同方向 Gabor 滤波器，下行为各主成分及累积解释方差。比较前两行的纹理方向，再观察前几个主成分保留的方差。*

**代码文件：** [`code/ch01_dsp/feature_extraction_comparison.py`](../../code/ch01_dsp/feature_extraction_comparison.py)  
**运行方式：** `python code/ch01_dsp/feature_extraction_comparison.py`

**3. 数据压缩**

**思想：** 用少数主成分表示原始数据。

**保留维度比例：**
$$\text{保留维度比例} = \frac{K}{D} \times 100\%$$

其中 $K$ 是保留的主成分数，$D$ 是原始维数。若讨论存储压缩率，还必须计入投影矩阵、样本数和数值精度，不能只用 $K/D$ 表示。

---

## 低秩近似和去噪

### 低秩近似

**问题：** 用低秩矩阵近似原始矩阵。

**方法：** 使用SVD的截断版本。

$$\mathbf{A}_r = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^H$$

其中 $r < \text{rank}(\mathbf{A})$。

**性质：** 根据 Eckart--Young--Mirsky 定理，截断 SVD 在所有秩不超过 $r$ 的矩阵中最小化 Frobenius 范数和谱范数近似误差。它保留的是奇异值意义下能量最大的方向，不等价于保留任意任务所需的全部信息。

### 信号去噪

**观测模型：**
$$\mathbf{Y} = \mathbf{S} + \mathbf{W}$$

其中 $\mathbf{S}$ 是低秩信号，$\mathbf{W}$ 是噪声。

**去噪方法：**

1. **SVD分解**
   $$\mathbf{Y} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^H$$

2. **阈值处理**
   $$\hat{\sigma}_i = \begin{cases} \sigma_i & \text{if } \sigma_i > \tau \\ 0 & \text{otherwise} \end{cases}$$

3. **重构**
   $$\hat{\mathbf{S}} = \mathbf{U} \hat{\boldsymbol{\Sigma}} \mathbf{V}^H$$

**适用条件与限制：**
- 当目标矩阵近似低秩、噪声主要落在较小奇异值方向时，阈值截断可以降低重构误差
- 阈值和保留秩需要根据噪声水平或验证指标选择；小奇异值方向也可能包含任务需要的信息

---

### 实践：低秩近似保留能量，却丢掉短事件 {#task-information-retention}

重构误差回答数值变化有多大，任务指标回答所需事件还能否被找到。构造两通道观测：第一通道恒为 100，第二通道只有一个幅度为 1 的短事件。保持输入不变，用未中心化的 SVD 做秩 1 重构，再用事先固定的第二通道阈值 0.5 检查事件：

```python
import numpy as np

event_observation = np.zeros((16, 2))
event_observation[:, 0] = 100.0
event_observation[8, 1] = 1.0
u, singular_values, vt = np.linalg.svd(event_observation, full_matrices=False)
rank_one = (u[:, :1] * singular_values[:1]) @ vt[:1]
relative_error = np.linalg.norm(event_observation - rank_one) / np.linalg.norm(event_observation)
retained_energy = singular_values[0]**2 / np.sum(singular_values**2)
event_threshold = 0.5
event_before = np.flatnonzero(event_observation[:, 1] >= event_threshold)
event_after = np.flatnonzero(rank_one[:, 1] >= event_threshold)
print("relative error / retained energy:", relative_error, retained_energy)
print("event positions before / after:", event_before, event_after)
```

相对 Frobenius 重构误差约 0.00242，保留能量超过 99.99%，但原来索引 8 的事件在阈值判决中消失。大幅值常量主导了总能量，秩 1 目标没有要求保留第二通道的事件。这是固定输入与固定检测器的反例，不是多样本检测率或真实故障识别成绩；这里也没有执行 PCA 的中心化。

迁移到表示学习时，先规定哪些事件、对象或时间边界要保留，再与重构误差一起检查。第 7.2 节的时间分箱和第 8.6 节的输入预算沿用这一检查方法；单位不同的多通道还需先确定尺度与误差权重，不能直接把幅值较小解释为不重要。

## 从子空间到频率估计

MUSIC 先把协方差矩阵的特征向量分成信号子空间和噪声子空间，再寻找与噪声子空间近似正交的导向向量。实验中的实信号包含两个正弦分量，因此 Hankel 矩阵的理想信号秩取 4。

![Matrix Decomposition Performance](/assets/ch01_matrix_decomposition_performance.png)

**代码文件：** [`code/ch01_dsp/music_algorithm.py`](../../code/ch01_dsp/music_algorithm.py)  
**运行方式：** `python code/ch01_dsp/music_algorithm.py`

*图 1.10：同一次实验中的两个步骤。左图按设定秩划分信号与噪声子空间，右图用噪声子空间构造 MUSIC 伪谱并读取峰值。参数为 $N=256$、SNR = 12 dB、归一化频率 0.100 和 0.145；这张图用于解释过程，不用于证明 MUSIC 普遍优于其他估计器。*

子空间方法还可用于阵列到达角估计；低秩近似可用于去噪和压缩。能否获得更小误差，取决于信号数估计、样本量、噪声模型和信号间隔。

---

## 本节小结

本节用三个操作分析观测：根据特征值或奇异值选择主要维度，用子空间正交性寻找信号参数，用截断分解完成低秩重构。

---

## 与后续章节的联系

后续可以用SVD或低秩分解压缩权重，用QR/SVD求解线性问题，用主方向观察表示中的方差分布。改变保留的秩时，同时记录重构误差和下游任务指标，检查被舍弃的分量是否影响任务。

[2.8 从数据中发现结构](../02_optimization/08_data_mining_patterns.md)把PCA坐标用于聚类与异常检测。比较原始特征和降维坐标，观察尺度、距离与保留维数如何改变样本分组及异常排序。

---

**下一章：** [第2章：优化与机器学习](../02_optimization/README.md)
