# 2.2 动量与自适应优化器

**核心问题：** 如何利用历史梯度调整更新方向和每个参数的步长？

沿用上一节的回归任务。换一批样本计算梯度，结果可能有些波动：某个参数的梯度上一批为正，下一批为负；也可能几个参数的梯度方向都比较稳定，但一个分量长期比另一个大得多。前一种情况让我们想知道「该往哪边走」，后一种情况让我们想知道「每个参数该走多大一步」。

如果熟悉 DSP，可以把每个参数的梯度看成一条随训练步变化的序列。**动量**像对带符号的梯度做平滑，保留持续出现的方向；**自适应方法**还会参考近期梯度平方的大小，调整各参数的有效步长。读到实验时，先在相同更新次数下看损失怎样变化，再用独立测试误差判断训练结果。曲线更平滑，和测试误差更小，是两件需要分别检查的事。

首读先跟着 [LMS](#lms-update) 算一次更新，再看[历史梯度的两种统计量](#选择依据)，最后到[同预算实验](#实验-在相同更新次数下比较-lms-与-adam)比较训练和测试结果。需要实现优化器时，再逐项回查 RMSprop、Adam 和 AdamW 的更新公式。

---

<a id="lms-update" name="lms-update"></a>

## 从自适应滤波的残差推导 LMS 更新

最小均方算法（Least Mean Squares，LMS）用目标输出与当前预测的差更新线性模型。输入向量 $\mathbf x_t$ 可以是一段滤波历史，也可以是一行回归特征；目标输出为 $d_t$：

$$
\hat d_t=\mathbf w_t^{\mathsf T}\mathbf x_t,\quad
e_t=d_t-\hat d_t,\quad
\ell_t=e_t^2.
$$

对当前样本求梯度并更新：

$$
\nabla_{\mathbf w}\ell_t=-2e_t\mathbf x_t,\qquad
\mathbf w_{t+1}=\mathbf w_t+2\eta e_t\mathbf x_t.
$$

若损失定义为 $\tfrac12 e_t^2$，梯度中的因子 2 会消失；比较学习率时应先统一损失定义。下面的单步计算与本节脚本一致：

```python
import numpy as np

lms_input = np.array([1.0, 2.0])
target = 3.0
weights = np.zeros(2)
learning_rate = 0.05
error = target - weights @ lms_input
gradient = -2 * error * lms_input
updated = weights - learning_rate * gradient
print("residual / gradient / new weights:", error, gradient, updated)
print("squared error before / after:", error**2, (target - updated @ lms_input)**2)
```

输出残差为 3，梯度为 `[-6, -12]`，新权重为 `[0.3, 0.6]`；这个样本的平方误差从 9 降至 2.25。每步只用一个样本；随机抽样时，它就是线性模型平方损失的 SGD 更新。本节比较脚本按固定顺序访问样本，属于逐样本增量更新。最小二乘描述目标，LMS 描述更新方法，二者分别回答“优化什么”和“怎样更新”。

这里用残差估计梯度，后面的优化器进一步保存梯度历史。语言模型会换成下一 token 的负对数概率，奖励驱动训练还要另行构造更新信号，见 [5.5](../05_llm_basics/05_rl_alignment.md)。

更新式、损失因子与 EMA 的统一约定见[附录 A.5](../appendix/A_math_reference.md#lms-ema-reference)。

## 梯度历史怎样改变更新方向和步长

<a id="momentum" name="momentum"></a>

### Momentum：对梯度序列做指数平滑

Momentum 对历史梯度做指数加权：

$$
v_t=\beta v_{t-1}+(1-\beta)g_t,
\qquad \theta_{t+1}=\theta_t-\eta v_t
$$

它可以平滑小批量梯度噪声，并在方向持续一致时累积更新。$\beta$ 越大，历史影响越长，但对方向变化的响应也越慢。

按单个参数看，$g_t$ 是输入序列，$v_t$ 是一阶递推的输出：这复用了 [1.3 的 IIR 递推](../01_dsp/03_filters.md)，只是被平滑的对象从观测采样值变成梯度。固定 $\beta$ 时，旧梯度的系数按 $\beta$ 的幂衰减；参数更新再使用 $v_t$。

梯度反复正负交替时，Momentum 平滑的带符号梯度可能因抵消而接近零；RMSprop 平滑的是梯度平方，不会发生这种正负抵消。

### 实践：梯度方向改变后，平滑结果多久转向

固定同一条梯度序列，只改变平滑系数：

```python
import numpy as np

gradient_sequence = np.r_[np.ones(8), -np.ones(12)]
smoothing_results = {}
for beta in (0.5, 0.9):
    state = gradient_sequence[0]
    smoothed = []
    for gradient in gradient_sequence:
        state = beta * state + (1 - beta) * gradient
        smoothed.append(state)
    smoothing_results[beta] = np.array(smoothed)
    negative_steps = np.flatnonzero(smoothing_results[beta][8:] < 0)
    print("beta / steps until negative:", beta, int(negative_steps[0]) + 1)
```

两组分别在方向改变后的第 2、7 步变为负数。此处初始化为首个梯度，便于比较转向滞后；Adam 的矩估计从零开始，并用下面的偏差修正处理启动影响。RMSprop 和 Adam 还平滑平方梯度，再用其调整尺度，不等于仅对梯度做一次线性滤波。这段练习不更新模型参数，也不用于评定哪个优化器训练更好。

<a id="rmsprop" name="rmsprop"></a>

### RMSprop：用梯度平方调整各参数的步长

RMSprop 维护平方梯度的移动平均：

$$
s_t=\rho s_{t-1}+(1-\rho)g_t^2
$$

$$
\theta_{t+1}=\theta_t-
\eta\frac{g_t}{\sqrt{s_t}+\epsilon}
$$

平方和开方均按元素计算。近期梯度尺度较大的参数会得到较小的有效步长。

<a id="adam-与-adamw" name="adam-与-adamw"></a>

### Adam 结合方向与尺度，AdamW 单独做权重衰减

Adam 同时估计一阶矩和二阶矩：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

初始化为零会让早期估计偏小，因此使用偏差修正：

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

$$
\theta_{t+1}=\theta_t-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

AdamW 将权重衰减作为独立更新项，而不是把 L2 项直接混入自适应梯度。它是 Transformer 训练中的常见起点，但学习率、权重衰减、$\beta$ 和调度仍需验证。

<span id="选择依据"></span>

下表对照各方法用于更新的历史量，以及每个参数需要保存的额外状态：

| 方法 | 使用历史方向 | 按参数调整尺度 | 额外状态 |
|---|---:|---:|---:|
| SGD | 否 | 否 | 无 |
| Momentum | 是 | 否 | 1 份 |
| RMSprop | 否 | 是 | 1 份 |
| Adam / AdamW | 是 | 是 | 2 份 |

表中的 1 份或 2 份状态是指每个参数各存 1 个或 2 个统计量。它们增加了内存开销；测试误差的变化要用独立数据判断。

---

## 实验：在相同更新次数下比较 LMS 与 Adam

更新次数相同时，哪个优化器的训练误差更低？在训练 MSE 曲线上找同一个横坐标。想知道模型在新样本上预测得怎样，再看独立测试集。

![LMS vs Adam](../../assets/ch02_lms_vs_adam.png)

*图2.2：相同单样本更新预算下，LMS 与 Adam 的训练 MSE、权重误差和独立测试集预测。横轴是参数更新次数，也等于本实验的样本访问次数。*

**代码文件：** [`code/ch02_optimization/lms_vs_adam.py`](../../code/ch02_optimization/lms_vs_adam.py)

```bash
python code/ch02_optimization/lms_vs_adam.py
```

默认命令比较两组预先指定的学习率。两个优化器都从零权重开始，每次用一个样本更新，并按相同顺序访问训练样本。损失都是 MSE，梯度都包含因子 2；Adam 按累计更新次数做偏差修正。测试集独立生成，并沿用训练集的真实回归系数。

**按需选学习率：** 参考 [2.1 的数据分工](01_gradient_descent.md#训练、验证和测试数据分别做什么)，用 `train_lms`、`train_adam` 在同一训练集上拟合，并在另划的验证集上各选一个学习率。保持相同的更新预算，选定后再比较测试 MSE；`run_experiment` 直接返回测试分数，适合最后评价。

---

<span id="本节小结"></span>

**下一节：** [2.3 优化器与模型的分工](03_optimization_and_traditional_ml.md)
