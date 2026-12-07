# 1.7 信号估计

**核心问题：** 已知提示音的波形，怎样从带噪录音估出它的幅度系数？换一次噪声，答案会变多少？

先看下面的实验图。左上是一次带噪观测：模板的频率和相位已知，只需找一个系数，让缩放后的模板尽量贴合观测。右上固定真实系数，多次更换噪声，看每次估出的值聚在哪里、散得有多开。先看懂这两格，就能区分「从一次观测给出估计」与「用多次试验检查估计误差」。

![已知正弦模板的幅度估计、重复试验分布与误差变化](../../assets/ch01_parameter_estimation.png)

*图 1.8：上排从一次观测到多次估计；下排分别改变样本数和噪声方差。计算与复跑步骤见[本节实验](#实验-已知波形时-噪声与样本量怎样影响幅度估计)。*

---

<a id="参数估计问题" name="参数估计问题"></a>

## 模板已知时，怎样从录音估出幅度

<span id="问题设置"></span>

设 $s_0[n]$ 是频率、相位都已知的单位幅度提示音。在第 $n$ 个采样点，麦克风读到的是缩放后的提示音加上噪声：

$$y[n]=A\,s_0[n]+w[n],\quad n=0,1,\ldots,N-1.$$

已知的是 $N$ 个观测 $y[n]$ 和模板 $s_0[n]$；要估的是同一个幅度系数 $A$，每一点的噪声 $w[n]$ 无法单独观测。最小二乘会比较各采样点的残差平方，选出让残差平方和最小的 $A$。

<a id="实验-已知波形时-噪声与样本量怎样影响幅度估计" name="实验-已知波形时-噪声与样本量怎样影响幅度估计"></a>

### 实验：样本从 100 增到 200，估计值还会波动多大

同一段正弦波，每次混入不同的噪声，估出的幅度会有波动。把每次估计用的样本数从 100 增到 200，看看多次估计值是否更集中。

在仓库根目录运行 [参数估计脚本](../../code/ch01_dsp/parameter_estimation.py)：

```bash
estimation_dir=$(mktemp -d)
python code/ch01_dsp/parameter_estimation.py --output "$estimation_dir/samples-100.png"
python code/ch01_dsp/parameter_estimation.py --samples 200 --output "$estimation_dir/samples-200.png"
```

先看两次输出里 `ls_statistics` 的 `variance`：默认约为 0.00396，增加样本后约为 0.00190。想单看噪声的影响，可将样本数恢复默认，只把噪声方差改为 `--noise-variance 0.4`。

<span id="为什么样本增多后-估计值更集中"></span>

#### 为什么样本增多后，估计值更集中

频率、相位和噪声方差已知，要估计的是实数幅度系数 $A$，允许取负值。

$$\mathbf y=A\mathbf h+\mathbf w,\qquad
h[n]=\sin(2\pi\cdot0.1n+\pi/4),\qquad
\mathbf w\sim\mathcal N(\mathbf0,\sigma^2\mathbf I).$$

这里的 $0.1$ 是归一化频率，单位为 cycles/sample。三种估计都使用同一模板和同一批观测：

$$\hat A_{\mathrm{LS}}=\hat A_{\mathrm{MLE}}
=\frac{\mathbf h^{\mathsf T}\mathbf y}{\mathbf h^{\mathsf T}\mathbf h},
\qquad \operatorname{CRB}(A)=\frac{\sigma^2}{\mathbf h^{\mathsf T}\mathbf h}.$$

每次保持真值 $A=2$，只重新生成噪声，共做 5000 次试验。样本数从 100 增到 200 后，模板能量从 50 增到 100，理论方差由 $0.2/50=0.004$ 降到 $0.2/100=0.002$，与上面的经验方差接近。

<span id="参数估计的例子"></span>

### 未知量也可以是频率、增益或时延

把未知量统记为 $\theta$，用 $s[n;\theta]$ 表示给定参数时模型预测的第 $n$ 个无噪声采样值。上面的幅度例子就是 $\theta=A$、$s[n;A]=A\,s_0[n]$。下面的似然与最小二乘都比较观测 $y[n]$ 和对应的预测 $s[n;\theta]$。

**例1：正弦波参数估计**
$$s(t; \theta) = A \sin(2\pi f t + \phi)$$

参数：$\theta = [A, f, \phi]^T$（幅度、频率、相位）

**例2：信道估计**
$$y[n] = h \cdot x[n] + w[n]$$

其中 $x[n]$ 是已知的发送序列，$\theta=h$ 是要估计的信道增益。

**例3：时延估计**
$$y[n] = s[n - \tau] + w[n]$$

参数：$\theta = \tau$（时延）

---

<a id="最大似然估计-maximum-likelihood-estimation-mle" name="最大似然估计-maximum-likelihood-estimation-mle"></a>

## 哪组参数最能解释这次观测（最大似然估计）

<a id="原理" name="原理"></a>

### 固定观测，构造参数的似然函数

**似然函数：** 把观测 $\mathbf{y}$ 固定，将其概率密度（离散情形为概率）视为参数 $\theta$ 的函数。

$$L(\theta; \mathbf{y}) = p(\mathbf{y}|\theta)$$

**最大似然估计：** 选择使似然函数最大的参数。

$$\hat{\theta}_{\text{ML}} = \arg\max_{\theta} L(\theta; \mathbf{y})$$

**对数似然函数：** 为了计算方便，通常最大化对数似然。

$$\hat{\theta}_{\text{ML}} = \arg\max_{\theta} \ln L(\theta; \mathbf{y})$$

### 高斯噪声下的MLE

**假设：** 噪声是AWGN，方差为 $\sigma^2$。

**似然函数：**
$$L(\theta; \mathbf{y}) = \prod_{n=0}^{N-1} \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(y[n] - s[n;\theta])^2}{2\sigma^2}\right)$$

**对数似然函数：**
$$\ln L(\theta; \mathbf{y}) = -\frac{1}{2\sigma^2} \sum_{n=0}^{N-1} (y[n] - s[n;\theta])^2 + \text{常数}$$

**最大化对数似然等价于最小化误差平方和：**
$$\hat{\theta}_{\text{ML}} = \arg\min_{\theta} \sum_{n=0}^{N-1} (y[n] - s[n;\theta])^2$$

### MLE 的渐近性质

以下性质需要模型可辨识、参数位于合适的内部区域、似然满足正则性条件，以及样本结构允许相应大样本极限：

**一致性：** 当 $N \to \infty$ 时，$\hat{\theta}_{\text{ML}} \to \theta_0$（真实参数）

**渐近正态性：** 当 $N$ 很大时，$\hat{\theta}_{\text{ML}}$ 近似高斯分布

**渐近有效性：** 在正则性条件满足且样本足够多时，MLE 可以逼近 Cramér-Rao 界

---

## 最小二乘估计（Least Squares Estimation, LSE）

<a id="原理-1" name="原理-1"></a>

### 用模型残差构造误差平方和

**最小二乘准则：** 最小化观测与模型的误差平方和。

$$\hat{\theta}_{\text{LS}} = \arg\min_{\theta} \sum_{n=0}^{N-1} (y[n] - s[n;\theta])^2$$

**与 MLE 的关系：** 在独立、同方差、零均值高斯加性噪声下，未加权 LSE 等价于 MLE。若噪声仍是零均值高斯，且协方差已知、正定并且不随待估参数变化，最大化似然等价于用协方差的逆矩阵加权残差，得到广义最小二乘。若样本独立但方差不同，这就简化为给每项残差平方乘以该样本方差的倒数。

### 线性最小二乘

**线性模型：**
$$y[n] = \mathbf{h}^T \mathbf{x}[n] + w[n]$$

其中 $\mathbf{h}$ 是参数向量，$\mathbf{x}[n]$ 是观测向量。

**矩阵形式：**
$$\mathbf{y} = \mathbf{X} \mathbf{h} + \mathbf{w}$$

其中 $\mathbf{X}$ 是设计矩阵。

若 $\mathbf X$ 满列秩，实数情形的闭式解为

$$
\widehat{\mathbf h}_{\mathrm{LS}}
=(\mathbf X^{\mathsf T}\mathbf X)^{-1}\mathbf X^{\mathsf T}\mathbf y.
$$

一般情形写作 $\widehat{\mathbf h}_{\mathrm{LS}}=\mathbf X^+\mathbf y$，其中 $\mathbf X^+$ 是 Moore–Penrose 伪逆；复数数据使用共轭转置 $\mathsf H$。

**计算特点：** 线性最小二乘可通过 QR、SVD 或迭代方法求解。写成闭式公式不等于实际计算时应显式求逆；计算成本和数值稳定性取决于矩阵规模与条件数。

### 非线性最小二乘

**非线性模型：** $s[n;\theta]$ 对 $\theta$ 非线性。

**求解方法：**
- 梯度下降法
- 牛顿法
- Levenberg-Marquardt算法

**适用范围：** 可处理参数以非线性方式进入观测模型的情况，但需要给出初值、停止条件和优化算法。

**缺点：** 需要迭代，可能陷入局部最优。

---

## 贝叶斯估计

<a id="原理-2" name="原理-2"></a>

### 结合先验与似然得到后验

**贝叶斯定理：**
$$p(\theta|\mathbf{y}) = \frac{p(\mathbf{y}|\theta) p(\theta)}{p(\mathbf{y})}$$

其中：
- $p(\theta|\mathbf{y})$：后验分布
- $p(\mathbf{y}|\theta)$：似然函数
- $p(\theta)$：先验分布
- $p(\mathbf{y})$：证据

**贝叶斯估计：** 利用后验分布进行估计。

### 常见的贝叶斯估计器

**1. 最大后验估计（MAP）**
$$\hat{\theta}_{\text{MAP}} = \arg\max_{\theta} p(\theta|\mathbf{y})$$

把后验取负对数，可以将似然与先验写成两项优化目标。[2.5 的线性高斯算例](../02_optimization/05_linear_logistic_regression.md#map-regularization)会推导高斯参数先验对应的 L2 正则项，并核对平方误差和与平均 MSE 的系数差别。

**2. 最小均方误差估计（MMSE）**
$$\hat{\theta}_{\text{MMSE}} = \mathbb E[\theta|\mathbf{y}] = \int \theta\,p(\theta|\mathbf{y})\,d\theta$$

**3. 最小绝对误差估计（MAE）**
$$\hat{\theta}_{\text{MAE}} = \text{median}(\theta|\mathbf{y})$$

### 贝叶斯 vs 频率学派

**频率学派（MLE）：**
- 参数是固定但未知的常数
- 估计器的性能由重复实验的分布决定

**贝叶斯学派：**
- 参数是随机变量
- 利用先验知识改进估计
- 结果是后验分布，不仅是点估计

**实际应用：** 先验可以在数据有限时提供正则化与不确定性表达，但结果依赖先验和模型是否合理，不能笼统断言一定优于频率学派估计。

---

### 固定真值时，先验会让幅度估计偏向哪里

沿用开头的正弦模板 $\mathbf h$、观测 $\mathbf y$ 和噪声方差 $\sigma^2$。对高斯先验 $A\sim\mathcal N(\mu_0,\tau_0^2)$，后验也是高斯分布：

$$v_N=\left(\frac{\mathbf h^{\mathsf T}\mathbf h}{\sigma^2}
+\frac1{\tau_0^2}\right)^{-1},\qquad
\mu_N=v_N\left(\frac{\mathbf h^{\mathsf T}\mathbf y}{\sigma^2}
+\frac{\mu_0}{\tau_0^2}\right).$$

先验均值设为 $\mu_0=1$、先验方差设为 $0.25$，用来观察先验和真值不一致时的偏差。后验均值的误差满足 $\mathrm{MSE}=\mathrm{Var}+\mathrm{Bias}^2$。输出中的经验方差来自固定真值、反复加噪声得到的一组后验均值；公式里的 $v_N$ 则是给定观测后的参数不确定性。后验均值可能有偏，这里的无偏 CRB 适用于 LS/MLE。

## 克拉美罗界（Cramér-Rao Bound, CRB）

CRB 在模型可辨识并满足正则条件时，给出无偏估计器方差的理论下界；它不是任意学习模型的测试误差下界。需要 Fisher 信息的标量、向量参数推导时，进入[估计精度下界](extensions/estimation_bounds.md)。主线先用下面的偏差、方差与 MSE 比较估计结果。

## 估计器性能指标

### 1. 偏差（Bias）

**定义：**
$$\operatorname{Bias}(\hat{\theta}) = \mathbb E[\hat{\theta}] - \theta$$

**无偏估计器：** $\text{Bias}(\hat{\theta}) = 0$

**有偏估计器：** $\text{Bias}(\hat{\theta}) \neq 0$

**例子：**
- MLE 在模型正确、可辨识并满足正则性条件时通常具有渐近无偏性
- 某些贝叶斯估计器可能有偏

### 2. 方差（Variance）

**定义：**
$$\operatorname{Var}(\hat{\theta}) = \mathbb E[(\hat{\theta} - \mathbb E[\hat{\theta}])^2]$$

**性质：**
- 方差越小，估计越稳定
- 对满足正则条件的无偏估计器，方差不低于相应 CRB

### 3. 均方误差（Mean Squared Error, MSE）

**定义：**
$$\operatorname{MSE}(\hat{\theta}) = \mathbb E[(\hat{\theta} - \theta)^2]$$

**分解：**
$$\text{MSE}(\hat{\theta}) = \text{Bias}^2(\hat{\theta}) + \text{Var}(\hat{\theta})$$

**权衡：** 有时接受小的偏差来换取更小的方差。

### 4. 一致性（Consistency）

**定义：** 当 $N \to \infty$ 时，$\hat{\theta} \xrightarrow{p} \theta$

**含义：** 对任意固定的正误差阈值，估计误差超过该阈值的概率随 $N$ 增大趋于零，不要求每次增加样本都更接近真值。

---


频率未知时需要另建似然和搜索过程，见[子空间频率估计](extensions/subspace_frequency_estimation.md)；这里先完成一个能逐式核对的标量实验。

| 迁移问题 | 观测中的未知量 | 额外检查 |
|---|---|---|
| 信道估计 | 导频响应中的增益或脉冲响应 | 导频已知、矩阵秩与时变条件 |
| 时延估计 | 模板相对观测的偏移 | 采样间隔、模板匹配与多径 |
| 生理周期估计 | 波形中的周期或事件时间 | 标注、伪迹和独立评价数据 |

这些是建模方向，不能从通用频率实验直接推出领域诊断效果。

---

<span id="本节小结"></span>
<span id="与后续章节的联系"></span>

接着用 [2.1 的梯度下降](../02_optimization/01_gradient_descent.md)逐步求解同一类平方误差目标。最大似然和最小二乘在本节的高斯观测模型下得到相同解，换噪声模型后需重新看似然。

**下一节：** [1.8 矩阵分解应用](08_matrix_decomposition.md)
