# 3.5 序列建模与一维信号处理

**核心问题：** 对同一段一维信号，当前位置的输出可以读取哪些输入？更早的观测怎样影响当前结果？

[3.2 的卷积核](02_cnn_essence.md#cnn的基本结构)在图像上滑动；处理振动读数时，同样的窗口可以沿时间轴滑动。如果设备在时刻 $t$ 就要判断异常，下一次读数还没有到。算例只改 $t+1$ 的读数，再比较时刻 $t$ 的输出：居中窗口和双向注意力能读到这项变化，前向递推和带因果掩码的注意力则只能使用当前及更早的读数。

<a id="顺序、采样间隔和历史状态怎样影响建模" name="顺序、采样间隔和历史状态怎样影响建模"></a>

## 沿时间轴取窗口，还是把历史写进状态

<span id="从二维局部特征转向有序输入"></span>
<span id="递推状态、时间卷积和长期依赖"></span>
<span id="文本、音频和测量序列中的有序观测"></span>
<span id="思考问题"></span>
<span id="序列数据的挑战"></span>
<span id="序列与图像的区别"></span>

先确定一个位置代表什么：文本的一步是一个 token，音频的一步可以是一个采样点或时频帧，传感器读数还可能不等间隔。三个位置的窗口固定覆盖三个输入位置；若采样间隔不固定，它覆盖的实际时长也会变。离线分析可以用两侧观测；在线输出要按输出时已有的数据定义窗口。

<a id="_1d-cnn如何处理一维信号" name="_1d-cnn如何处理一维信号"></a>

### 时间卷积：同一组核权重沿时间轴复用

<span id="沿时间轴滑动卷积核得到局部响应"></span>
<span id="与dsp的联系"></span>
<span id="适用场景"></span>

一个宽度为 3 的因果窗口在位置 $t$ 读取 $x_{t-2},x_{t-1},x_t$；居中窗口则读取 $x_{t-1},x_t,x_{t+1}$。同一组权重可以在各位置重复使用。它与 [DSP 滑动滤波](../01_dsp/03_filters.md)相似；逐项对照实现时，先确认是否翻转核，以及填充和步长。3.2 的 CNN 用不翻转核的互相关，下方教学脚本的固定边缘核则用 `np.convolve`。

<a id="rnn-怎样根据前一状态和当前输入更新表示" name="rnn-怎样根据前一状态和当前输入更新表示"></a>

### 状态递推：当前输入和前一状态共同决定新状态

<span id="同一状态更新函数沿时间步重复计算"></span>

在每一步，RNN 先计算 $h_t=f(h_{t-1},x_t)$，再根据 $h_t$ 计算输出 $y_t=g(h_t)$。它不必每次重读历史样本；早先的输入通过有限维状态影响当前位置。状态能保留哪些信息取决于更新规则和训练目标。

![RNN 的隐状态沿时间轴传递](../../assets/ch03_rnn_structure.png)

*图 3.5-1：每个时刻都从前一状态计算新状态。远处的观测如果要影响当前输出，需要经过中间状态。*

## 实验：对照固定卷积、状态递推与内容相关聚合

<a id="_1d-cnn-vs-rnn-vs-transformer" name="_1d-cnn-vs-rnn-vs-transformer"></a>

### 同一位置的输出分别读取哪些信息

<span id="_1d-cnn"></span>
<span id="transformer"></span>
<span id="按局部窗口、递推状态和可见范围选择结构"></span>

本节比较了三种处理序列的方式，实验另外加入距离加权作为对照：

| 方式 | 当前输出读取什么 | 权重或状态怎样确定 |
|---|---|---|
| 一维卷积 | 窗口内的输入 | 各位置复用同一个核 |
| 状态递推 | 前一状态与当前输入 | 按同一更新式产生新状态 |
| 距离加权 | 此处读取邻域，另混入全序列均值 | 邻域权重由位置偏移决定 |
| 内容相关注意力 | Mask 允许的来源 | 输入内容影响 Q/K 分数，再用权重汇总 Value |

运行[一维聚合对照脚本](../../code/ch03_deep_learning_fast/sequence_models_1d_signal.py)。命令会重写同名示例图：

```bash
python code/ch03_deep_learning_fast/sequence_models_1d_signal.py
```

![同一一维信号上的聚合结果与注意力矩阵](../../assets/ch03_sequence_models.png)

*图 3.5-2：先看顶部输入和中间各输出，再看底部热力图。选一行便固定了查询时刻，列表示各来源时刻；亮度表示权重，不是输出值。默认图使用双向注意力。*

卷积核、指数递推系数和 Q/K 投影均未训练。Q/K 在本例使用幅度和后向差分的固定投影，Value 使用幅度；即使投影不变，输入变了也能改变权重。居中卷积、混入全序列均值的距离对照和默认双向注意力都使用未来观测。

### 只改未来一个样本，检查哪些输出会变化

保留位置 0、1，只把位置 2 从 1 改成 3。运行前先判断：位置 1 的状态和两种注意力输出，哪些可能受到影响？从仓库根目录运行：

```python
import numpy as np
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch03_deep_learning_fast/sequence_models_1d_signal.py")
signal = np.array([1., 0., 1.])
changed = np.array([1., 0., 3.])
t = 1
for causal in (False, True):
    before, weights_before = demo.content_attention(signal, causal=causal)
    after, weights_after = demo.content_attention(changed, causal=causal)
    print("causal / output before / after:", causal, before[t], after[t])
    print("weight to position 2:", weights_before[t, 2], weights_after[t, 2])
print("state before / after:", demo.rnn_style_state(signal)[t],
      demo.rnn_style_state(changed)[t])
```

完成标准：指出双向注意力在位置 1 的输出变了、因果注意力对位置 2 的权重始终为零、递推状态在位置 1 保持不变。这里检验的是哪些输入能影响输出，不比较预测准确率。

<span id="本节小结"></span>

**继续读：** 依赖路径、训练并行度和内存代价在 [3.6](06_why_transformer_better.md)比较。把“位置 1 能看谁”换成“位置 100 怎样用到位置 1”，就能看出三种结构的计算路径为什么不同；标准注意力的分数矩阵随序列长度二次增长，是直接比较许多位置的代价之一。

<a id="rnn与状态空间模型的联系" name="rnn与状态空间模型的联系"></a>

## 选读：从线性状态递推看 RNN 的信息传递

想把刚才的指数递推与 DSP 的状态方程对照，或解释训练时梯度怎样回传，再读这里。

<span id="状态空间模型"></span>

[第 1 章的状态空间写法](../01_dsp/extensions/linear_systems.md)用状态 $\mathbf x_t$ 表示当前内部量，用 $\mathbf u_t$ 表示输入：

$$
\mathbf x_{t+1}=\mathbf A\mathbf x_t+\mathbf B\mathbf u_t,\qquad
\mathbf y_t=\mathbf C\mathbf x_t+\mathbf D\mathbf u_t.
$$

<a id="线性状态方程与非线性隐状态更新的对应" name="线性状态方程与非线性隐状态更新的对应"></a>

### 对齐输入时刻，再比较状态更新

<span id="rnn"></span>

简单 RNN 的输入记为 $\mathbf x_t$，隐藏状态记为 $\mathbf h_t$：

$$
\mathbf h_t=\tanh(\mathbf W_{hh}\mathbf h_{t-1}+\mathbf W_{xh}\mathbf x_t+\mathbf b_h),
\qquad
\mathbf y_t=\mathbf W_{hy}\mathbf h_t+\mathbf b_y.
$$

经典写法把吸收第 $t$ 次输入后的状态记为 $\mathbf x_{t+1}$，而这里的 RNN 把它记为 $\mathbf h_t$。对齐这个时刻，再比较输入、旧状态和映射矩阵。在去掉非线性、偏置并使用同一读出时序时，可对照线性的状态更新；上面两种输出式一个读取更新前的状态并允许直接输入项，另一个读取更新后的状态，不能逐下标直接等同。

<a id="多步-jacobian-连乘怎样影响梯度传播" name="多步-jacobian-连乘怎样影响梯度传播"></a>

### 远处梯度怎样经过多次状态更新

<span id="梯度消失"></span>
<span id="梯度爆炸"></span>
<span id="检查长序列中的状态与梯度变化"></span>
<span id="lstm和gru"></span>
<span id="lstm"></span>
<span id="gru"></span>

若损失 $L$ 只由末步输出得到，梯度回传时要经过每一步的 Jacobian（状态更新对前一状态的导数矩阵）：

$$
\mathbf J_t=\frac{\partial\mathbf h_t}{\partial\mathbf h_{t-1}},
\qquad
\nabla_{\mathbf h_1}L
=\mathbf J_2^{\mathsf T}\mathbf J_3^{\mathsf T}\cdots
\mathbf J_T^{\mathsf T}\nabla_{\mathbf h_T}L.
$$

连乘持续收缩或放大某些方向，梯度就可能消失或爆炸。LSTM 用输入门、遗忘门和输出门控制写入、保留与读出；GRU 用更新门和重置门调节状态。门控改变信息与梯度的传播条件，计算新状态仍需要上一状态。
