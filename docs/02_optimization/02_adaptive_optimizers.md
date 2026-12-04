# 2.2 动量与自适应优化器

**核心问题：** 如何利用历史梯度调整更新方向和每个参数的步长？

---

## Momentum

Momentum 对历史梯度做指数加权：

$$
v_t=\beta v_{t-1}+(1-\beta)g_t,
\qquad \theta_{t+1}=\theta_t-\eta v_t
$$

它可以平滑小批量梯度噪声，并在方向持续一致时累积更新。$\beta$ 越大，历史影响越长，但对方向变化的响应也越慢。

## RMSprop

RMSprop 维护平方梯度的移动平均：

$$
s_t=\rho s_{t-1}+(1-\rho)g_t^2
$$

$$
\theta_{t+1}=\theta_t-
\eta\frac{g_t}{\sqrt{s_t}+\epsilon}
$$

平方和开方均按元素计算。近期梯度尺度较大的参数会得到较小的有效步长。

## Adam 与 AdamW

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

## 选择依据

| 方法 | 使用历史方向 | 按参数调整尺度 | 额外状态 |
|---|---:|---:|---:|
| SGD | 否 | 否 | 无 |
| Momentum | 是 | 否 | 1 份 |
| RMSprop | 否 | 是 | 1 份 |
| Adam / AdamW | 是 | 是 | 2 份 |

自适应优化器增加优化器状态显存，也不保证所有任务上泛化更好。比较时应固定数据、初始化、训练预算和调度策略。

---

## 实验：在相同更新次数下比较 LMS 与 Adam

![LMS vs Adam](/assets/ch02_lms_vs_adam.png)

*图2.2：相同单样本更新预算下，LMS 与 Adam 的训练 MSE、权重误差和独立测试集预测。横轴是参数更新次数，也等于本实验的样本访问次数。*

**代码文件：** [`code/ch02_optimization/lms_vs_adam.py`](../../code/ch02_optimization/lms_vs_adam.py)

```bash
python code/ch02_optimization/lms_vs_adam.py
```

两个优化器都从零权重开始，批大小均为 1，每轮按相同固定顺序访问训练样本；每轮各更新 N 次，Adam 的偏差修正按累计更新次数计算。损失统一为 MSE，梯度均包含因子 2。测试集独立生成并共享真实回归系数，不参与训练。

在Python中调用 `run_experiment(learning_rate_lms=0.01, learning_rate_adam=0.001)` 可改变学习率。预先指定至少两组候选，记录训练误差、更新次数、样本访问次数与测试误差，按同一数据和预算比较优化器。若要选择配置，另划验证集，选定后再评价测试集。

---

## 本节小结

- Momentum 平滑并累积历史方向；RMSprop 按近期梯度尺度调整步长。
- Adam 组合一阶矩与二阶矩，AdamW 另行处理权重衰减。
- 优化器是实验变量，不应仅凭默认参数或训练损失选定。

---

**下一节：** [2.3 优化器与模型的分工](03_optimization_and_traditional_ml.md)
