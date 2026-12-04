# 专题：状态递推、稳定性与反馈

**从哪里进入：** 读完 [1.3 滤波器与卷积](../03_filters.md)，希望把差分方程写成状态递推，或与 [3.5 RNN](../../03_deep_learning_fast/05_sequence_models_and_1d_signals.md)比较时阅读。

本专题沿“当前输入—历史状态—当前输出”分析系统。LTI、冲激响应、卷积和频率响应的主要讲解在 1.3；滤波器参数选择见[窗与滤波器专题](advanced_topics.md)，随机隐状态估计见[随机过程专题](stochastic_processes.md)。

## 用状态保存下一步所需的历史

离散时间线性状态空间模型写为

$$
\begin{aligned}
s[n+1]&=As[n]+Bu[n],\\
y[n]&=Cs[n]+Du[n].
\end{aligned}
$$

状态 $s[n]$ 保存历史，输入 $u[n]$ 驱动状态，$D$ 表示当前输入直接影响输出的通路。零初始状态下，传递函数为

$$H(z)=C(zI-A)^{-1}B+D.$$

### 差分方程改写时怎样保留输入输出时序

取 $y[n]=0.5y[n-1]+u[n]$，定义计算当前输出前的状态 $s[n]=y[n-1]$。于是

$$
\begin{aligned}
s[n+1]&=0.5s[n]+u[n],\\
y[n]&=0.5s[n]+u[n].
\end{aligned}
$$

这里 $A=0.5,B=1,C=0.5,D=1$。若 $y[-1]=0$、输入为单位冲激，输出依次为 $1,0.5,0.25,\ldots$。保留直接通路后，与原差分方程在同一个时刻产生相同输出。

## 区分状态衰减与输入输出稳定性

零输入时，$s[n]=A^ns[0]$。离散时间有限维线性定常系统的零输入状态渐近衰减，当且仅当 $A$ 的所有特征值模小于 1。连续时间模型 $\dot s=As+Bu$ 则检查特征值实部是否小于 0。

输入输出的 BIBO 稳定检查冲激响应是否绝对可和。对因果有理离散时间 LTI 系统，它等价于传递函数的所有极点严格位于单位圆内。若状态实现包含不可控或不可观测模态，内部状态稳定性与输入输出稳定性还需分别检查。

1.3 中的 FIR 在系数有限时冲激响应绝对可和；有反馈的递推结构则要根据具体系数检查极点与数值行为。

## 输入能驱动哪些状态，输出能区分哪些状态

对 $d$ 维状态，线性定常系统的可控性与可观测性分别用下列矩阵判断：

$$\mathcal C=[B,AB,\ldots,A^{d-1}B].$$

$$\mathcal O=\begin{bmatrix}C\\CA\\\vdots\\CA^{d-1}\end{bmatrix}.$$

$\operatorname{rank}(\mathcal C)=d$ 表示可以通过输入在有限步内驱动全部状态方向；$\operatorname{rank}(\mathcal O)=d$ 表示可以从一段输出与已知输入恢复初始状态。比较系统时，应同时写明状态、输入、输出与矩阵维度。

## 用误差反馈改变后续输入

开环按预设输入运行；闭环把当前输出与目标比较，再调整输入：

```text
目标 r → 误差 e → 控制器 → 系统 → 输出 y
          ↑                         │
          └──────── 反馈 ────────────┘
```

比例控制使用 $e[n]=r[n]-y[n]$、$u[n]=k_pe[n]$。增益改变响应速度，也可能引入振荡；分析时还要计入采样、计算延迟与测量噪声。

若系统含当前输入的直接通路，不能先假设已知当前 $y[n]$ 再顺序计算 $u[n]$。对上述标量模型，当 $1+k_pD\ne0$ 时，同时代入反馈关系可得

$$u[n]=\frac{k_p(r[n]-Cs[n])}{1+k_pD}.$$

这是同一时刻的代数关系。若控制器实际读取上一时刻输出，则应写成 $u[n]=k_p(r[n]-y[n-1])$，并按含该延迟的闭环模型分析，不能悄悄混用两种时序。

第 6 章 Agent 同样会根据工具返回调整后续动作。可以比较目标、观测和行动的反馈关系；其离散工具行为和不确定环境，需要单独设置超时、错误检查与停止条件，线性稳定性结论仍按上述模型条件使用。

## 与 RNN 对照状态更新和梯度传播

RNN 的隐状态更新为

$$h[n]=\sigma(W_hh[n-1]+W_xx[n]+b).$$

它与状态空间模型都保存历史，但采用可学习参数和非线性更新。训练时，反向传播需要连乘各时间步的 Jacobian；比较其奇异值与激活函数导数，可以分析梯度衰减或放大。

LSTM 的门逐元素调节旧状态与新候选状态的贡献，它们不等同于线性系统中由秩条件定义的可控性和可观测性。具体门控与序列实验见 3.5。

## 实践：核对冲激响应、状态与输出的时间索引

下面是可直接运行的 NumPy 例子，比较原差分方程与改写后的状态模型：

```python
import numpy as np

def compare_recursions(inputs, coefficient=0.5, initial_output=0.0):
    previous_y = state = float(initial_output)  # y[-1]，不是 y[0]。
    direct, state_output, before, delayed = [], [], [], []
    for current_u in inputs:
        before.append(state)
        direct_y = coefficient * previous_y + current_u
        state_y = coefficient * state + current_u
        delayed.append(state)  # 错写成 y[n]=s[n] 会延迟一拍。
        direct.append(direct_y)
        state_output.append(state_y)
        previous_y = direct_y
        state = coefficient * state + current_u
    return {"direct": np.array(direct), "state": np.array(state_output),
            "before": np.array(before), "delayed": np.array(delayed)}

u = np.zeros(8)
u[0] = 1
records = {a: compare_recursions(u, a) for a in (0.5, 0.9, 1.1)}
for coefficient, record in records.items():
    assert np.allclose(record["direct"], record["state"])
    assert np.allclose(record["delayed"][1:], record["direct"][:-1])
    print(coefficient, record["state"])

def same_time_control(state, target, gain):
    if np.isclose(1 + gain, 0):
        raise ValueError("singular same-time feedback")
    return gain * (target - 0.5 * state) / (1 + gain)

control_u = same_time_control(state=0, target=1, gain=1)
control_y = control_u  # C*s + D*u，此处 s=0、D=1。
assert np.isclose(control_u, 1 * (1 - control_y))
print("同一时刻闭环输入与输出", control_u, control_y)
```

系数 0.5、0.9 的冲激输出分别衰减，1.1 则增长；错误地把状态直接当当前输出时，第一项从 1 变为 0，后续整体延迟一拍。同一时刻反馈算例的输入与输出均为 0.5。

最低实践：将初始输出改为 2，并换成含多个非零值的输入，核对两种递推。保存系数、更新前状态、当前输出与极点，区分“内部状态怎样保存历史”和“输出在什么时候产生”。RNN 的隐状态没有天然的 $y[n-1]$ 含义，需要按其实际更新与输出映射检查。

**返回：** [第 1 章](../README.md) · **继续：** [随机状态估计](stochastic_processes.md)或 [RNN 与序列模型](../../03_deep_learning_fast/05_sequence_models_and_1d_signals.md)
