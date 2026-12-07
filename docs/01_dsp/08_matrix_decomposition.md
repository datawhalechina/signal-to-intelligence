# 1.8 矩阵分解应用

**核心问题：** 用一个主要分量近似整张读数表后，第二路原来会报警的那个点还会报警吗？

两路传感器同时记录 16 个采样点。每行放同一时刻的两个读数，每列对应一路传感器。第一路一直是 100；第二路除了索引 8 的读数跳到 1，其余都是 0。第二路读数达到 0.5 就报警，原表中只有索引 8 满足这个条件。

---

<span id="实践-低秩近似保留能量-却丢掉短事件"></span>

<a id="task-information-retention" name="task-information-retention"></a>

## 实践：用一个分量还原两路读数，再比较报警结果

把原表拆成两张同样大小的表，两张相加可以还原原表。这两张表就是两个分量，各有 16 行、2 列，并不是各管一路传感器。现在只用贡献最大的一张来近似原表：参与重构的分量从两个减到一个，采样点和传感器数量都不变。

![第二路的尖峰从 1 降到约 0.063，低于同一条 0.5 报警阈值](../public/diagrams/ch01-svd-spike-threshold.svg)

两图只画第二路，使用相同的纵轴和报警阈值。左图索引 8 的尖峰越过虚线；右图同一位置还有读数，却不再报警。下面用奇异值分解（SVD）复算右图：用最大奇异值和对应向量构成的那一项做重构，这就叫秩 1 近似。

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

重构前的报警索引是 `[8]`，重构后是 `[]`。整张表的相对 Frobenius 重构误差约为 0.00242，保留的平方和超过原矩阵的 99.99%。第一路持续为 100，主导了这个整体数字；第二路索引 8 从 1 降到约 0.063，对整体误差的影响小，却改变了报警结果。

保持报警阈值为 0.5，把参与重构的分量从一个改成两个，再比较整张表的重构误差和索引 8 的报警结果。

迁移到表示学习时，先规定哪些事件、对象或时间边界要保留，再与重构误差一起检查。第 7.2 节的时间分箱和第 8.6 节的输入预算沿用这一检查方法；单位不同的多通道还需先确定尺度与误差权重，不能直接把幅值较小解释为不重要。

---

<a id="矩阵分解基础" name="矩阵分解基础"></a>

## SVD 怎样把矩阵拆成可逐项保留的分量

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

<span id="qr分解"></span>

<details>
<summary>查阅：QR 分解怎样用于最小二乘</summary>

本段选读：QR 常用于数值求解；本章通向表示学习的主要计算使用 SVD、协方差与 PCA。

**定义：** 对 $m\geq n$ 的矩阵，约化 QR 分解可写成具有标准正交列的矩阵与上三角矩阵的乘积。

$$\mathbf{A} = \mathbf{Q} \mathbf{R}$$

其中：
- $\mathbf{Q}$：$m \times n$、满足 $\mathbf Q^{\mathsf H}\mathbf Q=\mathbf I$ 的矩阵
- $\mathbf{R}$：$n \times n$ 上三角矩阵

**应用：** 数值稳定的最小二乘求解。

</details>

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



## 主成分分析（Principal Component Analysis, PCA）

<a id="原理" name="原理"></a>

### 中心化、协方差分解与主方向投影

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

![PCA 主方向与公式生成的 Gabor 滤波器](../../assets/ch01_feature_extraction.png)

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

<span id="子空间方法"></span>
<span id="信号子空间和噪声子空间"></span>
<span id="频率估计的深入入口"></span>
<span id="从子空间到频率估计"></span>

要分辨相近的频率，而不是压缩数据时，可读[用噪声子空间估计多个频率](extensions/subspace_frequency_estimation.md)。其中的 [MUSIC 图](extensions/subspace_frequency_estimation.md#从子空间到频率估计)可对照选取信号子空间与读取伪谱峰这两步。

---

<span id="本节小结"></span>
<span id="与后续章节的联系"></span>

[2.8 数据模式分析](../02_optimization/08_data_mining_patterns.md)把 PCA 坐标用于聚类与异常检测：对比原始坐标和降维坐标下的分组与异常排序。

**下一章：** [第2章：优化与机器学习](../02_optimization/README.md)
