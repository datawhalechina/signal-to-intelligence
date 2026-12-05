# 专题：时间序列相关结构与递推估计

**从哪里进入：** 读完 [1.5 随机信号](../05_random_signals.md)和 [1.7 参数估计](../07_signal_estimation.md)，需要用历史观测预测或估计动态状态时阅读。

均值、相关函数、平稳性、高斯过程和 PSD 的定义以 1.5 为准。本专题比较三种具体计算：马尔可夫状态转移、AR / MA 的相关结构，以及 Kalman 的预测与校正。状态方程的时间索引见[状态递推专题](linear_systems.md)。

## 用转移矩阵预测离散状态的分布

一阶马尔可夫链把下一状态的条件分布写为 $P_{ij}=P(X_{n+1}=j\mid X_n=i)$。各行非负且和为 1；行向量分布通过 $\pi_{n+1}=\pi_nP$ 更新。

以晴、阴、雨三种状态为例：

$$P=\begin{bmatrix}0.7&0.2&0.1\\0.3&0.4&0.3\\0.2&0.3&0.5\end{bmatrix}.$$

从 $\pi_0=[1,0,0]$ 出发，第一步为 $[0.7,0.2,0.1]$。满足 $\pi=\pi P$ 的分布在转移后保持不变；有限不可约、非周期链会从任意初始分布收敛到唯一平稳分布。这个模型把历史压缩为当前离散状态，语言模型则通常利用更长的 token 前缀。

一次随机路径、路径上的累计频率和某个时刻的理论分布是三个不同对象。配图的分布曲线直接由 $\pi_{n+1}=\pi_nP$ 计算，不用一条路径的频率代替。唯一平稳分布也不足以保证逐时刻收敛：两个状态必然交替时，平稳分布为 $[0.5,0.5]$，从单一状态出发的分布却持续交替。

## 用 AR 与 MA 表达历史依赖和扰动

AR($p$) 用历史值预测当前值：

$$X_t=\sum_{i=1}^p\phi_iX_{t-i}+\epsilon_t.$$

MA($q$) 用当前与有限个历史扰动组成观测：

$$X_t=\epsilon_t+\sum_{i=1}^q\theta_i\epsilon_{t-i}.$$

这里取零均值、有限方差白噪声 $\epsilon_t$。ARMA 将两种结构组合。因果平稳 AR 模型需要多项式 $1-\sum_i\phi_i z^i$ 的根位于单位圆外；例如平稳 AR(1) 要求 $|\phi|<1$，归一化 ACF 为 $\rho(k)=\phi^{|k|}$。

| 模型 | 理论 ACF | 理论 PACF | 可尝试的比较 |
|---|---|---|---|
| AR($p$) | 拖尾 | $p$ 阶后截断 | 改变历史阶数，检查预测残差 |
| MA($q$) | $q$ 阶后截断 | 拖尾 | 比较扰动影响持续的步数 |
| ARMA | 通常均拖尾 | 通常均拖尾 | 比较不同阶数的验证误差与残差 |

以上形态用于通常的可识别、平稳且 MA 部分可逆等条件下的模型判断。有限样本的 ACF/PACF 会有估计误差，应结合时间顺序留出的验证集与残差检查选择阶数。

脚本生成高斯 AR(1) 时，从方差 $\sigma_\epsilon^2/(1-\phi^2)$ 的平稳分布初始化，再加入独立高斯扰动；不同系数复用相同的标准正态随机数，便于比较。样本 ACF 采用去样本均值、每个滞后均用相同分母的估计，有限长度下通常不会精确等于理论 $\phi^{|k|}$。

## 用 Kalman 预测与校正估计隐状态

设线性状态与观测模型为

$$
\begin{aligned}
s_{t+1}&=As_t+w_t,\\
y_t&=Cs_t+v_t.
\end{aligned}
$$

取模型已知，过程噪声和观测噪声零均值、时间不相关，彼此及与初始状态不相关，协方差分别为 $Q,R$。先由上一步估计预测当前状态：

$$
\begin{aligned}
\hat s_{t|t-1}&=A\hat s_{t-1|t-1},\\
P_{t|t-1}&=AP_{t-1|t-1}A^{\mathsf T}+Q.
\end{aligned}
$$

观测到来后，计算预测残差、增益与校正：

$$r_t=y_t-C\hat s_{t|t-1}.$$

$$K_t=P_{t|t-1}C^{\mathsf T}(CP_{t|t-1}C^{\mathsf T}+R)^{-1}.$$

$$\hat s_{t|t}=\hat s_{t|t-1}+K_tr_t.$$

校正后的协方差可用 Joseph 形式计算：

$$
\begin{aligned}
P_{t|t}&=(I-K_tC)P_{t|t-1}(I-K_tC)^{\mathsf T}\\
&\quad+K_tRK_t^{\mathsf T}.
\end{aligned}
$$

初始时间需要另行约定：脚本的 `x0, P0` 是观测 $y_0$ 到来前对 $s_0$ 的先验，第0步直接校正；从第1步才执行上式的预测与校正。合成数据也为第0步生成真实观测，不能用默认零值充当一次测量。

逆矩阵写法要求残差协方差可逆，实现时通常用线性方程求解。按上述二阶统计条件得到线性最小均方误差估计；在线性高斯条件下，状态估计还等于给定观测的条件均值。

在 $C=1$、预测方差固定的标量例子中，增益为 $K=P/(P+R)$，增大 $R$ 会减小当前观测的校正权重。递推中 $P$ 也会变化，因此应固定同一条真实状态和观测，只改变滤波器的噪声假设，分别记录增益与估计误差。$Q$ 则描述状态预测的过程噪声。

Kalman 增益按已知模型与协方差计算；它和注意力权重都参与加权，但依据不同，不能把增益直接当作学到的语义相关性。迁移到模型学习时，先说明哪些关系已知、哪些参数需要由训练数据估计。

## 实验：比较状态序列、AR 相关性与 Kalman 误差

脚本使用合成过程，绘制离散路径与理论分布、AR 时序与 ACF，以及固定观测下的 Kalman 估计、误差与残差：

```bash
python code/ch01_dsp/stochastic_processes_demo.py
```

![离散路径与理论分布、AR 相关性及固定观测下的 Kalman 校正](../../public/assets/ch01_stochastic_processes.png)

*图：第一行区分一次状态路径、逐时刻理论分布与转移矩阵；第二行比较正负 AR 系数的时序和样本／理论 ACF；第三行固定状态与观测，比较不同假设 R 下的 MSE，并显示基线预测残差。阴影由模型内残差方差计算，不是这条路径已经验证的覆盖率。*

[打开实验原图](../../public/assets/ch01_stochastic_processes.png)，逐行查看坐标、图例与参数。

从仓库根目录运行下面的检查，复用同一脚本的函数，不产生图片：

```python
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np

spec = spec_from_file_location("stochastic_demo", "code/ch01_dsp/stochastic_processes_demo.py")
demo = module_from_spec(spec)
spec.loader.exec_module(demo)
result = demo.run_experiment(seed=42)
print("平稳分布", result["stationary"])
print("第1步理论分布", result["distributions"][1])
for assumed_r, record in result["filters"].items():
    print("假设 R", assumed_r, "首步增益", record["gain"][0], "MSE", record["mse"])
first_mean, first_var, prior_mean, prior_var = demo.kalman_filter(
    [1.0], [[0.9]], [[1.0]], [[0.1]], [[1.0]], x0=0.0, P0=1.0)
assert np.allclose([first_mean[0], first_var[0]], [0.5, 0.5])
assert np.allclose([prior_mean[0], prior_var[0]], [0, 1])
```

1. 更换初始状态，观察转移序列；另用 $\pi_{n+1}=\pi_nP$ 计算分布，与脚本输出的理论平稳分布比较。
2. 改变 AR(1) 系数，比较时序图与 ACF 的衰减或符号变化。
3. 固定合成观测，比较已提供的 `R=0.1、1、10` 三组滤波假设，保存增益、预测残差和估计 MSE；不要在修改 R 时重新生成一份“真实观测”。

保存参数与图表，分别解释状态转移、历史依赖与观测校正的作用。该脚本展示机制；拟合真实数据时，按时间划分训练与验证区间，检查趋势、季节项与工况变化，再选择是否差分、去趋势或改用其他模型。

这里的 MSE 来自一条固定合成路径，不用于选择跨任务的通用 R。若要估计方法的平均收益，应预先确定独立路径和统计方式；真实设备还要检查噪声假设与工况变化。

## 从标量预测到语言模型继续读什么

AR 模型根据固定阶数的数值历史计算线性预测；第 3 章学习状态更新，第 4 章按内容聚合历史，第 5 章预测词表概率。复用的是“条件于历史预测下一步”的问题，输出空间与参数学习方法分别在对应章节解释。

需要区分误差方差加权与注意力融合时，继续看 [7.3 的双传感器算例](../../07_multimodal_llm/02_qwen_vl.md#sensor-fusion-and-attention)，核对测量对象、独立误差与缺失观测。

**返回：** [第 1 章](../README.md) · **继续：** [序列模型](../../03_deep_learning_fast/05_sequence_models_and_1d_signals.md)
