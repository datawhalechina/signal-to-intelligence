# 附录 A：数学与符号参考

按章补基础用下表；查公式、符号和适用条件用[公式目录](#目录)。查术语见[术语表](G_glossary.md)。

<span id="d-1-章节前置总览"></span>

## 各章需要哪些数学基础

| 章节 | 需要先懂什么 | 读正文时要会什么 | 公式入口 |
| --- | --- | --- | --- |
| 第 1 章 DSP | 复数、三角函数、求和与卷积 | 能解释幅度/相位、时域/频域和卷积输出 | [A.3](#a-3-复数基础)、[A.4](#a-4-信号处理) |
| 第 2 章优化 | 导数、梯度、概率均值 | 能读懂目标函数、梯度更新和训练/验证划分 | [A.1](#a-1-线性代数与微积分)、[A.5](#a-5-优化与统计学习) |
| 第 3 章深度学习 | 矩阵乘法、链式法则、卷积 | 能追踪张量维度并说明反向传播更新什么 | [A.1](#a-1-线性代数与微积分)、[A.6](#a-6-深度学习) |
| 第 4 章 Transformer | 点积、softmax、矩阵维度 | 能检查 Q/K/V 的形状和 softmax 的归一化轴 | [A.7](#a-7-transformer) |
| 第 5 章 LLM | 条件概率、交叉熵 | 能区分训练目标、下一 token 分布和生成循环 | [A.2](#a-2-概率、统计与信息论)、[A.8](#a-8-llm-训练与生成) |
| 第 6 章 LLM 应用 | 第 5 章的概率与生成基础 | 能区分模型概率输出、外部证据和系统评价指标 | [A.8](#a-8-llm-训练与生成)、[A.10](#a-10-数值计算与评价指标) |
| 第 7 章多模态 | 向量相似度、交叉熵、注意力 | 能解释“编码—投影—对齐—融合”各自改变什么 | [A.9](#a-9-多模态表示与对齐) |
| 第 8 章工程 | 数值精度、复杂度、评价口径 | 能同时报告质量、时延、显存和吞吐量 | [A.10](#a-10-数值计算与评价指标) |

随机过程与线性系统可在第 1 章按需选读：[随机过程](../01_dsp/extensions/stochastic_processes.md)、[线性系统](../01_dsp/extensions/linear_systems.md)。

## 使用方式

- 正文首次引入公式时负责解释问题背景，本附录负责统一写法和边界。
- 同一符号在局部章节有特殊含义时，以该章紧邻公式的定义为准。
- 概率公式中的对数底必须结合上下文说明：自然对数对应 nat，以 2 为底对应 bit。
- 数值公式默认使用实数；涉及复数时显式使用共轭转置 $\mathsf H$。

<span id="d-7-按问题快速查找"></span>

## 目录

- [A.0 符号与维度约定](#a-0-符号与维度约定)
- [A.1 线性代数与微积分](#a-1-线性代数与微积分)
- [A.2 概率、统计与信息论](#a-2-概率、统计与信息论)
- [A.3 复数基础](#a-3-复数基础)
- [A.4 信号处理](#a-4-信号处理)
- [A.5 优化与统计学习](#a-5-优化与统计学习)
- [A.6 深度学习](#a-6-深度学习)
- [A.7 Transformer](#a-7-transformer)
- [A.8 LLM 训练与生成](#a-8-llm-训练与生成)
- [A.9 多模态表示与对齐](#a-9-多模态表示与对齐)
- [A.10 数值计算与评价指标](#a-10-数值计算与评价指标)

---

## A.0 符号与维度约定

### 排版约定

| 写法 | 含义 | 示例 |
| --- | --- | --- |
| $x$、$X$ | 标量或随机变量 | 学习率 $\alpha$、随机变量 $X$ |
| $\mathbf{x}$ | 列向量 | $\mathbf{x}\in\mathbb R^d$ |
| $\mathbf{X}$ | 矩阵 | token 表示 $\mathbf{X}\in\mathbb R^{n\times d}$ |
| $x_i$、$X_{ij}$ | 向量或矩阵元素 | 第 $i$ 个特征、矩阵第 $(i,j)$ 项 |
| $(\cdot)^{\mathsf T}$ | 实数转置 | $\mathbf{x}^{\mathsf T}\mathbf{y}$ |
| $(\cdot)^{\mathsf H}$ | 复共轭转置 | $\mathbf{x}^{\mathsf H}\mathbf{y}$ |
| $\widehat{x}$ | 估计值或预测值 | $\widehat{y}$ |
| $\mathbb E$、$\operatorname{Var}$、$\operatorname{Cov}$ | 期望、方差、协方差 | $\mathbb E[X]$ |

### 常用维度符号

| 符号 | 含义 |
| --- | --- |
| $N$ | 样本数或离散信号长度，具体含义由局部上下文给出 |
| $n$ | 序列中的 token 数 |
| $d$ | 模型隐藏维度 |
| $d_k,d_v$ | 注意力中 key/query 与 value 的维度 |
| $h$ | 注意力头数；数值微分中也可能表示步长 |
| $C$ | 类别数或通道数 |
| $B$ | batch size |

### 基本运算

矩阵乘法与实向量内积：

$$
(\mathbf A\mathbf B)_{ij}=\sum_k A_{ik}B_{kj},
\qquad
\langle\mathbf x,\mathbf y\rangle=\mathbf x^{\mathsf T}\mathbf y.
$$

复向量内积使用共轭转置：

$$
\langle\mathbf x,\mathbf y\rangle=\mathbf x^{\mathsf H}\mathbf y.
$$

常用范数：

$$
\|\mathbf x\|_2=\sqrt{\sum_i|x_i|^2},
\qquad
\|\mathbf A\|_F=\sqrt{\sum_{i,j} |A_{ij}|^2}.
$$

---

<span id="d-4-向量空间与图结构"></span>

## A.1 线性代数与微积分

### 线性映射、投影与相似度

仿射映射：

$$
\mathbf y=\mathbf W\mathbf x+\mathbf b,
\quad
\mathbf W\in\mathbb R^{d_{out}\times d_{in}}.
$$

向量 $\mathbf u$ 在非零向量 $\mathbf v$ 上的投影：

$$
\operatorname{proj}_{\mathbf v}\mathbf u
=\frac{\mathbf v^{\mathsf T}\mathbf u}{\mathbf v^{\mathsf T}\mathbf v}\mathbf v.
$$

余弦相似度：

$$
\operatorname{cos}(\mathbf u,\mathbf v)
=\frac{\mathbf u^{\mathsf T}\mathbf v}{\|\mathbf u\|_2\|\mathbf v\|_2},
\qquad \mathbf u,\mathbf v\neq\mathbf 0.
$$

### 梯度、Jacobian 与链式法则

以下采用列向量梯度，并假设变量为实数：

$$
\nabla_{\mathbf x}(\mathbf a^{\mathsf T}\mathbf x)=\mathbf a,
\qquad
\nabla_{\mathbf x}(\mathbf x^{\mathsf T}\mathbf A\mathbf x)
=(\mathbf A+\mathbf A^{\mathsf T})\mathbf x.
$$

若 $\mathbf y=f(\mathbf x)\in\mathbb R^m$、$\mathbf x\in\mathbb R^n$，且 $L$ 为标量，则

$$
\nabla_{\mathbf{x}}L
=\mathbf{J}_{\mathbf{y}\leftarrow\mathbf{x}}^{\mathsf T}\nabla_{\mathbf{y}}L,
\qquad
[\mathbf J_{\mathbf y\leftarrow\mathbf x}]_{ij}
=\frac{\partial y_i}{\partial x_j}.
$$

常见标量导数：

$$
\frac{d}{dx}x^p=px^{p-1},
\qquad
\frac{d}{dx}e^x=e^x,
\qquad
\frac{d}{dx}\log x=\frac1x\quad(x>0).
$$

---

<span id="d-5-概率与信息论"></span>

## A.2 概率、统计与信息论

### 期望、方差与协方差

$$
\mathbb E[X]=\sum_x x\,p(x)\quad\text{（离散）},
\qquad
\mathbb E[X]=\int x\,p(x)\,dx\quad\text{（连续）}.
$$

$$
\operatorname{Var}(X)
=\mathbb E[(X-\mathbb E[X])^2]
=\mathbb E[X^2]-(\mathbb E[X])^2.
$$

$$
\operatorname{Cov}(X,Y)
=\mathbb E[(X-\mathbb E[X])(Y-\mathbb E[Y])].
$$

### 高斯分布

一维高斯分布：

$$
p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].
$$

$d$ 维高斯分布：

$$
p(\mathbf x)=\frac{
\exp\left[-\frac12(\mathbf x-\boldsymbol\mu)^{\mathsf T}
\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right]
}{(2\pi)^{d/2}|\boldsymbol\Sigma|^{1/2}}.
$$

该密度写法要求协方差矩阵 $\boldsymbol\Sigma$ 正定；奇异协方差需要使用退化分布的处理方式。

### 熵、交叉熵、KL 散度与互信息

$$
H(P)=-\sum_x P(x)\log P(x),
$$

$$
H(P,Q)=-\sum_xP(x)\log Q(x),
$$

$$
D_{\mathrm{KL}}(P\|Q)
=\sum_xP(x)\log\frac{P(x)}{Q(x)},
$$

$$
I(X;Y)=D_{\mathrm{KL}}(P_{XY}\|P_XP_Y)
=H(X)-H(X\mid Y).
$$

$D_{\mathrm{KL}}$ 一般不对称，因此不是距离度量。

---

<span id="d-2-复数与信号变换"></span>

## A.3 复数基础

本节编号保持稳定，供第 1 章傅里叶内容直接引用。

### 表示

$$
z=a+jb=re^{j\theta}=r(\cos\theta+j\sin\theta),
$$

其中

$$
r=|z|=\sqrt{a^2+b^2},
\qquad
\theta=\operatorname{atan2}(b,a),
\qquad
j^2=-1.
$$

`atan2` 能保留象限信息，并处理 $a=0$ 的情况。

### 共轭与欧拉公式

$$
z^*=a-jb,
\qquad
|z|^2=zz^*,
\qquad
e^{j\theta}=\cos\theta+j\sin\theta.
$$

$$
\cos\theta=\frac{e^{j\theta}+e^{-j\theta}}2,
\qquad
\sin\theta=\frac{e^{j\theta}-e^{-j\theta}}{2j}.
$$

---

<span id="d-6-随机过程与线性系统"></span>

## A.4 信号处理

### 采样与归一化频率

以采样率 $f_s$ 对连续信号 $x_c(t)$ 采样：

$$
x[n]=x_c(nT_s),
\qquad
T_s=\frac1{f_s}.
$$

模拟频率 $f$ 对应数字角频率 $\omega=2\pi f/f_s$。对带限信号，避免频谱混叠通常要求采样率严格高于最高频率的两倍，并配合实际抗混叠滤波器。

### DFT 与逆变换

$$
X[k]=\sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N},
$$

$$
x[n]=\frac1N\sum_{k=0}^{N-1}X[k]e^{j2\pi kn/N}.
$$

不同库可能把归一化因子放在正变换、逆变换或两侧，比较结果时必须确认约定。

### 卷积与 LTI 系统

$$
y[n]=(x*h)[n]=\sum_{m=-\infty}^{\infty}x[m]h[n-m].
$$

在变换存在且满足相应收敛条件时：

$$
\mathcal F\{x*h\}=\mathcal F\{x\}\,\mathcal F\{h\}.
$$

离散时间 LTI 系统 BIBO 稳定的充要条件是 $\sum_n|h[n]|<\infty$。对因果有理系统，这等价于所有极点严格位于单位圆内。

### 自相关的时延方向与功率谱

对宽平稳复过程，取后时刻减前时刻为时延，采用负指数正变换：

$$
R_x[k]=\mathbb E[x[n+k]x^*[n]],\qquad
S_x(\omega)=\sum_{k=-\infty}^{\infty}R_x[k]e^{-j\omega k}.
$$

这里 $\omega$ 是数字角频率；谱线可按广义函数理解。稳定 LTI 滤波器的响应为 $H(\omega)=\sum_mh[m]e^{-j\omega m}$，对应 $S_y(\omega)=|H(\omega)|^2S_x(\omega)$。有限记录的归一化与中心化见 [1.5](../01_dsp/05_random_signals.md#遍历性-ergodicity)。

### 小波的尺度归一化

本教程连续小波采用能量归一化、正尺度 $a>0$：

$$
W(a,b)=\frac1{\sqrt{|a|}}\int_{-\infty}^{\infty}x(t)
\psi^*\!\left(\frac{t-b}{a}\right)dt.
$$

离散 Ricker 算例按采样点求和，尺度—频率换算与功率／系数幅值图的单位见 [1.4](../01_dsp/04_time_freq.md#小波变换-wavelet-transform)。

### 能量、功率与信噪比

$$
E_x=\sum_{n=-\infty}^{\infty}|x[n]|^2,
\qquad
P_x=\lim_{N\to\infty}\frac1{2N+1}\sum_{n=-N}^{N}|x[n]|^2.
$$

若 $P_s$ 和 $P_n$ 使用同一口径估计信号与噪声功率，则

$$
\operatorname{SNR}=\frac{P_s}{P_n},
\qquad
\operatorname{SNR}_{\mathrm{dB}}=10\log_{10}\frac{P_s}{P_n}.
$$

---

## A.5 优化与统计学习

### 经验风险与正则化

$$
\widehat R(\mathbf w)=\frac1N\sum_{i=1}^N
\ell(f_{\mathbf w}(\mathbf x_i),y_i),
$$

$$
L_{\mathrm{reg}}(\mathbf w)=\widehat R(\mathbf w)+\lambda\Omega(\mathbf w).
$$

常见选择为 $\Omega(\mathbf w)=\|\mathbf w\|_2^2$，但权重衰减与“把 L2 项直接加到损失”在所有优化器中并不完全等价。

<a id="map-l2-reference" name="map-l2-reference"></a>

### 高斯参数先验与 L2 系数

设 $\mathbf X\in\mathbb R^{N\times d}$、$\mathbf w,\boldsymbol\mu\in\mathbb R^d$，观测噪声独立同分布为 $\mathcal N(0,\sigma^2)$，先验为 $\mathcal N(\boldsymbol\mu,\tau^2\mathbf I)$，两个方差均为已知正数。负对数后验中与参数有关的项为

$$
J(\mathbf w)=\frac{\|\mathbf y-\mathbf X\mathbf w\|_2^2}{2\sigma^2}
+\frac{\|\mathbf w-\boldsymbol\mu\|_2^2}{2\tau^2}.
$$

若拟合项使用平方误差和，等价正则系数为 $\lambda_{\mathrm{sum}}=\sigma^2/\tau^2$；若使用平均 MSE，则为 $\lambda_{\mathrm{mean}}=\sigma^2/(N\tau^2)$。两者均将系数乘在 $\|\mathbf w-\boldsymbol\mu\|_2^2$ 前，约定全部参数分量都受先验约束。推导与非零先验算例见 [2.5](../02_optimization/05_linear_logistic_regression.md#map-regularization)。

<a id="lms-ema-reference" name="lms-ema-reference"></a>

### LMS 更新与指数移动平均

实数输入 $\mathbf x_t\in\mathbb R^d$、目标 $d_t$、残差 $e_t=d_t-\mathbf w_t^{\mathsf T}\mathbf x_t$，按单样本损失 $\ell_t=e_t^2$ 更新：

$$
\nabla\ell_t=-2e_t\mathbf x_t,\qquad
\mathbf w_{t+1}=\mathbf w_t+2\eta e_t\mathbf x_t.
$$

对给定的梯度序列，指数移动平均为

$$
\mathbf m_t=\beta\mathbf m_{t-1}+(1-\beta)\mathbf g_t,\qquad 0\le\beta<1.
$$

LMS 改变参数，EMA 聚合历史；将 EMA 用作动量时，再由其输出构造参数更新。初始化与启动偏差分别说明，数值练习见 [2.2](../02_optimization/02_adaptive_optimizers.md#lms-update)。

### 常用损失

均方误差：

$$
L_{\mathrm{MSE}}=\frac1N\sum_{i=1}^N(y_i-\widehat y_i)^2.
$$

这里没有乘 $1/2$，因此对预测值的导数为 $2(\widehat y_i-y_i)/N$。若每个样本有 $D$ 个输出，并对全部元素取均值，分母为 $ND$；第 3 章 MLP 的实现采用这一约定。使用半均方误差也可以，但损失名称、显示值与反向传播必须一致，不能无说明地省略梯度中的因子 2。

$C$ 类交叉熵，其中 $y_{ic}$ 是目标分布、$p_{ic}$ 是预测概率：

$$
L_{\mathrm{CE}}=-\frac1N\sum_{i=1}^N\sum_{c=1}^C
y_{ic}\log p_{ic}.
$$

### 梯度下降与 Adam

$$
\mathbf w_{t+1}=\mathbf w_t-\alpha\nabla L(\mathbf w_t).
$$

对 Adam，令 $\mathbf{g}_t=\nabla L(\mathbf w_t)$，平方、除法和开方均按元素计算：

$$
\mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t,
$$

$$
\mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t^{\odot 2},
$$

$$
\widehat{\mathbf{m}}_t=\frac{\mathbf{m}_t}{1-\beta_1^t},
\qquad
\widehat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_2^t},
$$

$$
\mathbf w_{t+1}=\mathbf w_t-
\alpha\frac{\widehat{\mathbf{m}}_t}{\sqrt{\widehat{\mathbf{v}}_t}+\epsilon}.
$$

### 凸性边界

若可行域为凸集、目标为凸函数，则任一局部最优也是全局最优；解仍可能不存在或不唯一。深度网络通常是非凸优化问题，不能沿用这一全局保证。

---

## A.6 深度学习

### 神经元与激活函数

$$
\mathbf h=\phi(\mathbf W\mathbf x+\mathbf b).
$$

| 函数 | 定义 | 导数或说明 |
| --- | --- | --- |
| ReLU | $\max(0,x)$ | $x\neq0$ 时为 $\mathbb 1_{x>0}$；$x=0$ 处实现选择一个次梯度 |
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$ | $\sigma(x)(1-\sigma(x))$ |
| Tanh | $\tanh x$ | $1-\tanh^2x$ |
| Softmax | $p_i=e^{z_i}/\sum_j e^{z_j}$ | $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$ |

### CNN 中的局部运算

许多深度学习库把“卷积层”实现为互相关。以一维输入为例：

$$
y_c[n]=b_c+\sum_{c'=1}^{C_{in}}\sum_{m=0}^{K-1}
w_{c,c'}[m]x_{c'}[n+m].
$$

它与 DSP 卷积的差别是核没有翻转；训练时核由数据学习，因此不影响其作为可学习局部模式提取器的作用。

### 反向传播

反向传播不是另一套求导规则，而是把 A.1 的链式法则按计算图反向复用。若 $L=L(\mathbf h_L)$，则每层都把上游梯度与本层局部 Jacobian 相乘；连乘的尺度解释了梯度消失与梯度爆炸风险。

---

## A.7 Transformer

### 缩放点积注意力

令输入 $\mathbf X\in\mathbb R^{n\times d}$，单头投影为

$$
\mathbf Q=\mathbf X\mathbf W_Q\in\mathbb R^{n\times d_k},
\quad
\mathbf K=\mathbf X\mathbf W_K\in\mathbb R^{n\times d_k},
\quad
\mathbf V=\mathbf X\mathbf W_V\in\mathbb R^{n\times d_v}.
$$

$$
\operatorname{Attention}(\mathbf Q,\mathbf K,\mathbf V)
=\operatorname{softmax}_{\text{key}}
\left(\frac{\mathbf Q\mathbf K^{\mathsf T}}{\sqrt{d_k}}+\mathbf M\right)\mathbf V.
$$

softmax 对每个 query 所对应的 key 轴归一化。允许连接处 $M_{ij}=0$，被屏蔽处通常取 $M_{ij}=-\infty$ 或足够小的可表示数。因果掩码要求位置 $i$ 不能读取 $j>i$ 的位置。

### 多头注意力

$$
\operatorname{head}_r
=\operatorname{Attention}(\mathbf X\mathbf W_Q^{(r)},
\mathbf X\mathbf W_K^{(r)},\mathbf X\mathbf W_V^{(r)}),
$$

$$
\operatorname{MHA}(\mathbf X)
=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)\mathbf W_O.
$$

标准全注意力的分数矩阵为 $n\times n$，其主要时间和显存开销随序列长度呈二次增长；精确复杂度还取决于投影维度和实现。

### 正弦位置编码

$$
\operatorname{PE}(p,2i)=\sin\left(p/10000^{2i/d}\right),
$$

$$
\operatorname{PE}(p,2i+1)=\cos\left(p/10000^{2i/d}\right).
$$

这是固定绝对位置编码的一种形式，不代表现代 LLM 都采用该方案；RoPE 等方法会以不同方式把相对位置信息注入 query 和 key。

### LayerNorm、残差与 FFN

对单个 token 的 $d$ 维表示 $\mathbf x$：

$$
\mu=\frac1d\sum_{i=1}^d x_i,
\qquad
\sigma^2=\frac1d\sum_{i=1}^d(x_i-\mu)^2,
$$

$$
\operatorname{LayerNorm}(\mathbf x)
=\boldsymbol\gamma\odot\frac{\mathbf x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\boldsymbol\beta.
$$

残差连接与逐 token 前馈网络可写为

$$
\mathbf y=\mathbf x+F(\mathbf x),
\qquad
\operatorname{FFN}(\mathbf x)=\mathbf W_2\phi(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2.
$$

这里 $\mathbf x\in\mathbb R^d$ 为列向量，$\mathbf W_1\in\mathbb R^{d_{ff}\times d}$、$\mathbf b_1\in\mathbb R^{d_{ff}}$，$\mathbf W_2\in\mathbb R^{d\times d_{ff}}$、$\mathbf b_2\in\mathbb R^d$，输出仍为 $d$ 维。批量代码按行存放 token 时，应转置相应权重，不能直接混用两套乘法顺序。

Pre-LN 与 Post-LN 的归一化位置不同，不能只凭上述组件公式判断具体架构。

---

## A.8 LLM 训练与生成

后训练的公式按用途查阅：[5.5](../05_llm_basics/05_rl_alignment.md#grpo)定义同一提示的组均值、总体标准差与相对优势；[训练目标专题](../05_llm_basics/extensions/alignment_details.md#grpo-组内优势与裁剪目标)核对策略概率比、正负裁剪项及 KL。LMS 残差与策略优势承担反馈作用，但不是可直接互换的数学量。

### 自回归分解与训练目标

$$
p_\theta(x_{1:T})=\prod_{t=1}^T p_\theta(x_t\mid x_{<t}).
$$

token 级负对数似然：

$$
L_{\mathrm{NLL}}(\theta)
=-\frac1T\sum_{t=1}^T\log p_\theta(x_t\mid x_{<t}).
$$

训练时通常使用真实历史 token 作为条件；生成时把已选出的 token 追加到上下文，二者共享下一 token 条件分布，但运行过程不同。

### 温度采样与困惑度

$$
p_i(\tau)=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)},
\qquad \tau>0.
$$

较低温度通常使分布更尖锐，较高温度使其更平缓；它改变采样分布，不保证事实正确性。

若平均交叉熵使用自然对数：

$$
\operatorname{PPL}=\exp(L_{\mathrm{NLL}}).
$$

若使用以 2 为底的对数，则 $\operatorname{PPL}=2^{L_{\mathrm{NLL}}}$。只有在相同 tokenizer、数据与计分口径下，困惑度才适合直接比较。

### LoRA

对冻结权重 $\mathbf W_0\in\mathbb R^{d_{out}\times d_{in}}$，低秩更新写为

$$
\mathbf W=\mathbf W_0+\Delta\mathbf W,
\qquad
\Delta\mathbf W=\frac{\alpha}{r}\mathbf B\mathbf A,
$$

其中

$$
\mathbf A\in\mathbb R^{r\times d_{in}},
\qquad
\mathbf B\in\mathbb R^{d_{out}\times r}.
$$

该层新增可训练参数量为 $r(d_{in}+d_{out})$。实际节省比例取决于插入层、是否训练偏置及其他模块，rank 小也不自动保证任务效果。

---

## A.9 多模态表示与对齐

<a id="sensor-fusion-reference" name="sensor-fusion-reference"></a>

### 同量测量的逆方差融合

若 $z_i=T+\epsilon_i$ 测量同一标量，误差零均值、相互独立且方差 $r_i>0$ 已知，则最小方差线性无偏加权为

$$
a_i=\frac{r_i^{-1}}{\sum_j r_j^{-1}},\qquad
\widehat T=\sum_i a_i z_i,\qquad
\operatorname{Var}(\widehat T)=\frac1{\sum_j r_j^{-1}}.
$$

求和仅覆盖可用观测。$a_i$ 无单位，$r_i$ 与估计方差使用测量单位的平方；相关误差需要完整协方差，偏差也不能由上述方差项替代。与注意力融合的区别及缺失观测算例见 [7.3](../07_multimodal_llm/03_multimodal_architecture.md#sensor-fusion-and-attention)。

### 归一化表示与相似度

给定两种模态编码器 $f$、$g$：

$$
\mathbf v_i=\frac{f(x_i)}{\|f(x_i)\|_2},
\qquad
\mathbf t_i=\frac{g(y_i)}{\|g(y_i)\|_2},
\qquad
s_{ij}=\mathbf v_i^{\mathsf T}\mathbf t_j.
$$

归一化后点积等于余弦相似度。若模型训练时未采用该归一化，不能默认向量模长没有信息。

### 对称 InfoNCE

对 batch 中 $B$ 个匹配样本，假设每个查询只有一个标注正样本且两侧按配对索引排列，图像或信号到文本方向：

$$
L_{x\to y}=-\frac1B\sum_{i=1}^B
\log\frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^B\exp(s_{ij}/\tau)}.
$$

反方向 $L_{y\to x}$ 对相似度矩阵按列归一化，对称目标为

$$
L_{\mathrm{contrastive}}=\frac12(L_{x\to y}+L_{y\to x}).
$$

批内其他样本被当作负例；重复内容、近义描述或错误配对会产生假负例，因此损失值不能脱离数据构造解释。

一图多描述不直接使用单位阵标签。等权正样本目标、矩形矩阵与两方向归一化见[第 7 章训练专题](../07_multimodal_llm/extensions/multimodal_training_details.md#对比学习目标)，不要将其与“正样本概率求和后取对数”的目标混用。

### patch、视觉 token 与计算量

对于 $H\times W$ 图像和不重叠的 $P\times P$ patch，若高宽可整除：

$$
N_{patch}=\frac HP\frac WP.
$$

高宽同时放大 $k$ 倍时，patch 数约增至 $k^2$ 倍；若使用全注意力，仅视觉 token 的注意力分数规模约增至 $k^4$ 倍。实际系统还受分块、token 压缩、局部注意力和文本长度影响。

信号模态同样可以把波形窗口、时频块或事件片段映射成 token。对齐公式不要求输入必须是图像，关键是编码器、时间或空间定位以及配对监督是否保留任务所需信息。

<a id="patch-invertibility-reference" name="patch-invertibility-reference"></a>

### patch 重排与线性映射的可逆条件

若高宽可整除、无裁剪，$C$ 通道图像展平为不重叠 patch 时，保存的标量总数为 $N_{patch}P^2C=HWC$，这一步只是重排。对单个 patch 的一般线性映射

$$
\mathbf z=\mathbf W\mathbf x,\qquad
\mathbf x\in\mathbb R^{P^2C},\quad
\mathbf W\in\mathbb R^{d\times P^2C},
$$

要在已知 $\mathbf W$、精确运算下恢复任意输入，需要满列秩 $\operatorname{rank}(\mathbf W)=P^2C$，因此 $d\ge P^2C$ 是必要条件，但维度足够仍不保证秩足够。数值恢复稳定性还取决于条件数。这里的“投影”指一般线性映射，不要求正交；它的可逆性也不代表下游任务质量。像素抽取、均值与展平对照见 [7.4](../07_multimodal_llm/04_high_resolution.md#sampling-and-patches)。

---

<span id="d-3-数值方法与优化"></span>

## A.10 数值计算与评价指标

<a id="probability-scoring-reference" name="probability-scoring-reference"></a>

### 二分类概率评分与校准

标签 $y_i\in\{0,1\}$，正类预测概率 $p_i$。本教程使用二元 Brier 分数与自然对数负对数似然：

$$
L_{\mathrm{Brier}}=\frac1N\sum_i(p_i-y_i)^2,
\qquad
L_{\mathrm{NLL}}=-\frac1N\sum_i\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big].
$$

NLL 上式在 $0<p_i<1$ 时直接使用；端点按极限处理，给真实标签分配零概率时损失为无穷。该 Brier 约定只对正类计算平方误差，不是对两个类别的平方误差再求和。

二分类总体校准要求 $\Pr(Y=1\mid\widehat P=p)=p$，对预测概率分布几乎处处成立。有限样本通常按概率区间报告样本数、平均概率与事件频率；较低的 Brier 或 NLL 不单独证明完全校准。温度缩放练习与独立数据要求见 [5.6](../05_llm_basics/06_evaluation.md#probability-calibration)。

### 稳定 softmax 与 log-sum-exp

softmax 对整体平移不变，因此实现时通常减去最大 logit：

$$
\operatorname{softmax}(\mathbf z)_i
=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},
\qquad m=\max_j z_j.
$$

$$
\operatorname{LSE}(\mathbf z)
=m+\log\sum_j e^{z_j-m}.
$$

### 浮点误差与梯度检查

在正常舍入且不发生上溢、下溢的简化模型下：

$$
\operatorname{fl}(x)=x(1+\delta),
\qquad |\delta|\leq\epsilon.
$$

中心差分：

$$
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}.
$$

其截断误差为 $O(h^2)$、舍入误差约为 $O(\epsilon/h)$，因此无量纲理想模型下常取 $h \sim \epsilon^{1/3}$；实际步长还要结合变量与函数尺度。

### 分类指标

$$
\operatorname{Precision}=\frac{TP}{TP+FP},
\qquad
\operatorname{Recall}=\frac{TP}{TP+FN},
$$

$$
F_1=2\frac{\operatorname{Precision}\cdot\operatorname{Recall}}
{\operatorname{Precision}+\operatorname{Recall}}.
$$

分母为零时必须声明实现约定。多分类任务还需说明 macro、micro 或 weighted 聚合方式；检测任务则必须同时说明匹配阈值和 IoU 等判定规则。
