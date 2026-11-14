# 第1章扩展：高级DSP话题

本文档包含第1章的深度扩展内容，适合想深入理解DSP的读者。

---

## E1.1 窗函数详解

### 为什么需要窗函数

在实际应用中，我们只能截取有限长度的信号。当观测区间不能使截取后的周期延拓在边界连续时，能量会扩散到邻近频点，形成**频谱泄漏**（spectral leakage）。

**问题：** 边界不连续或正弦分量在观测区间内不是整数周期时，DFT 频谱会出现旁瓣。信号长度是否为 2 的幂主要影响部分 FFT 实现的效率，不是泄漏产生的原因。

**解决方案：** 用窗函数逐渐减小信号的边界值。

### 常见窗函数

#### 1. 矩形窗（Rectangular Window）

$$w[n] = 1, \quad 0 \leq n < N$$

**优点：** 在相同长度的这些常见窗中，主瓣最窄，较容易区分邻近频率

**缺点：** 旁瓣较高，强分量容易掩盖邻近弱分量

#### 2. Hann窗

$$w[n] = 0.5 - 0.5\cos\left(\frac{2\pi n}{N-1}\right)$$

**优点：** 主瓣宽度和旁瓣抑制之间的常用折中

**缺点：** 频率分辨率一般

#### 3. Hamming窗

$$w[n] = 0.54 - 0.46\cos\left(\frac{2\pi n}{N-1}\right)$$

**优点：** 第一旁瓣通常低于 Hann 窗

**缺点：** 边界不为0

#### 4. Blackman窗

$$w[n] = 0.42 - 0.5\cos\left(\frac{2\pi n}{N-1}\right) + 0.08\cos\left(\frac{4\pi n}{N-1}\right)$$

**优点：** 旁瓣衰减较强，适合抑制远离主峰的泄漏

**缺点：** 频率分辨率最差

### 选择窗函数的建议

- **需要区分很近的等强频率？** → 优先比较主瓣较窄的窗，并增加观测长度
- **需要观察强分量旁边的弱分量？** → 优先比较旁瓣较低的窗
- **没有明确指标？** → 先用 Hann 窗作为基线，再同时检查主瓣宽度和旁瓣水平

---

## E1.2 多速率信号处理

### 采样率转换

有时需要改变信号的采样率：
- **上采样**：增加采样率（插值）
- **下采样**：减少采样率（抽取）

### 上采样（Upsampling）

**步骤：**
1. 在原始样本之间插入0
2. 用低通滤波器平滑

**数学表达：**
$$y[n] = \begin{cases} x[n/L] & \text{if } n \text{ is multiple of } L \\ 0 & \text{otherwise} \end{cases}$$

然后用低通滤波器处理。

### 下采样（Downsampling）

**步骤：**
1. 用低通滤波器防止混叠
2. 每M个样本取一个

**数学表达：**
$$y[n] = x[nM]$$

### 应用

- **音频处理**：转换采样率（如44.1 kHz → 48 kHz）
- **图像处理**：图像金字塔
- **通信系统**：多速率滤波器组

---

## E1.3 随机信号处理

### 确定性信号 vs 随机信号

**确定性信号：** 可以用公式精确描述（如正弦波）

**随机信号：** 单次实现不能由确定函数完全指定，需要用概率模型描述；给定历史后仍可能具有可预测结构

### 自相关函数（Autocorrelation）

**定义：**
$$R[k] = E[x[n]x[n+k]]$$

**含义：** 信号与其延迟版本的相似程度

**应用：**
- 检测周期性
- 估计信号功率
- 设计维纳滤波器

### 互相关函数（Cross-correlation）

**定义：**
$$R_{xy}[k] = E[x[n]y[n+k]]$$

**应用：**
- 信号检测
- 时延估计
- 信号匹配

### 功率谱密度（Power Spectral Density, PSD）

**定义：**
$$S[k] = \mathcal{F}(R[k])$$

**含义：** 信号在不同频率的功率分布

**估计方法：**
- Periodogram：直接计算
- Welch方法：分段平均（更稳定）

---

## E1.4 滤波器设计

### FIR滤波器设计

**有限冲激响应（FIR）滤波器：**
$$y[n] = \sum_{k=0}^{M-1} b_k x[n-k]$$

**优点：**
- 系数有限时冲激响应绝对可和，因此满足 BIBO 稳定
- 可以有线性相位
- 易于实现

**缺点：**
- 需要很多系数才能达到陡峭的截止

### IIR滤波器设计

**无限冲激响应（IIR）滤波器：**
$$y[n] = \sum_{k=0}^{M} b_k x[n-k] - \sum_{k=1}^{N} a_k y[n-k]$$

**优点：**
- 用少量系数达到陡峭的截止
- 计算效率高

**缺点：**
- 可能不稳定
- 相位响应非线性

### 常见滤波器类型

1. **Butterworth滤波器**：幅频响应在通带内最大平坦
2. **Chebyshev滤波器**：允许通带或阻带波纹，以换取给定阶数下更窄的过渡带
3. **Elliptic滤波器**：同时允许通带和阻带波纹，在相同指标下通常可用更低阶数实现

---

## E1.5 与深度学习的连接

### 卷积神经网络中的卷积

**DSP中的卷积：**
```python
y[n] = sum(x[m] * h[n-m] for m)
```

**CNN中的卷积：**
```python
output = sum(input * learned_kernel)
```

二者都包含局部加权求和，但边界不同：DSP 卷积通常分析固定 LTI 系统；CNN 的核通过训练得到，多数框架实际计算互相关，并结合多通道、偏置、非线性和多层结构。

### 位置编码与傅里叶变换

**傅里叶变换：** 用不同频率的正弦波分解信号

**Transformer位置编码：** 用不同频率的正弦波编码位置

```python
# 傅里叶变换
X[k] = sum(x[n] * exp(-j*2*pi*k*n/N))

# 位置编码
PE[pos, 2i] = sin(pos / 10000^(2i/d))
PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
```

正弦位置编码把位置映射为多组周期坐标，使注意力层能够区分不同位置。模型是否利用这些坐标、能否外推到训练长度之外，还取决于训练数据和模型结构。

---

## E1.6 推荐论文

### 经典论文

1. **Cooley & Tukey (1965)** - "An Algorithm for the Machine Calculation of Complex Fourier Series"
   - FFT算法的原始论文
   - 改变了信号处理的历史

2. **Nyquist (1928)** - "Certain Topics in Telegraph Transmission Theory"
   - 采样定理的原始论文
   - 奠定了数字信号处理的基础

### 现代应用

1. **Vaswani et al. (2017)** - "Attention Is All You Need"
   - Transformer论文
   - 使用不同频率的正弦和余弦函数表示位置；与傅里叶基有形式联系

2. **He et al. (2016)** - "Deep Residual Learning for Image Recognition"
   - ResNet论文
   - 卷积神经网络的经典之作

---

## E1.7 进一步学习

### 书籍

- **"Discrete-Time Signal Processing" by Oppenheim & Schafer**
  - DSP的经典教科书
  - 深度和广度都很好

- **"The Scientist and Engineer's Guide to Digital Signal Processing" by Smith**
  - 更直观的讲解
  - 适合初学者

### 在线资源

- **MIT OpenCourseWare** - 6.341 Discrete-Time Signal Processing
- **Stanford** - EE261 The Fourier Transform and its Applications
- **Coursera** - Digital Signal Processing Specialization

### 实践项目

1. **音频处理**
   - 实现均衡器（EQ）
   - 实现噪音消除

2. **图像处理**
   - 实现图像滤波
   - 实现图像压缩

3. **通信系统**
   - 实现调制和解调
   - 实现信道均衡

---

**返回：** [第1章：传统数字信号处理](../README.md)
