# 4.1 自注意力机制

**核心问题：** 每个位置怎样计算聚合权重，并从其他位置得到新的表示？

---

## 从状态递推到位置间直接聚合

### RNN 和注意力怎样传递信息

RNN 用状态递推传播信息；全自注意力则为每个 Query 计算它与可见 Key 的分数，再用归一化权重聚合 Value。位置能否交互由 Mask 决定，因此“任意位置直接连接”只适用于未被屏蔽的全注意力。

### Q、K、V、分数与掩码分别表示什么

- **Query（Q）**：用于发起匹配的投影表示
- **Key（K）**：用于被匹配的投影表示
- **Value（V）**：被权重聚合的投影表示
- **Attention Score**：Q 和 K 的匹配程度
- **Attention Weight**：softmax 后得到的归一化聚合系数
- **Mask**：限制哪些 Query—Key 连接参与计算

### 文本、图像 patch 与多模态序列中的位置交互

- 文本理解中的上下文建模
- 机器翻译中的对齐关系
- 长序列依赖建模
- 图像 patch 与多模态 token 的全局交互

---

## 每行权重怎样决定当前位置的输出

对序列中的每个位置，自注意力都会产生一行权重。权重矩阵的第 $i$ 行决定哪些位置的 Value 参与形成第 $i$ 个输出，以及各自所占比例。

与 RNN 沿时间步传递状态不同，训练阶段的全注意力可以一次计算整张分数矩阵；自回归推理仍需逐 token 生成。

---

## Q/K 点积、softmax 与 Value 加权和

令输入序列表示为 $\mathbf X\in\mathbb R^{n\times d}$，单头投影得到 $\mathbf Q,\mathbf K\in\mathbb R^{n\times d_k}$ 和 $\mathbf V\in\mathbb R^{n\times d_v}$：

$$
\operatorname{Attention}(\mathbf Q,\mathbf K,\mathbf V)
=\operatorname{softmax}_{\text{key}}
\left(\frac{\mathbf Q\mathbf K^{\mathsf T}}{\sqrt{d_k}}\right)\mathbf V.
$$

其中：
- $\mathbf Q$：查询投影
- $\mathbf K$：键投影
- $\mathbf V$：值投影

这里的 softmax 对每个 query 对应的 key 轴归一化，因此每一行权重之和为 1。完整的符号和带 Mask 公式见[附录 A.7](../appendix/A_math_reference.md#a-7-transformer)。

这个公式可以拆成三步理解：
1. 用 $\mathbf Q\mathbf K^{\mathsf T}$ 计算 Query—Key 点积分数
2. 用 softmax 沿 Key 轴归一化分数
3. 用权重对 $\mathbf V$ 做加权求和，得到新的表示

---

## 为什么需要 Q / K / V？

一个常见问题是：为什么不直接让 token 两两比较，然后加权求和？为什么要专门拆成 Q、K、V 三个投影？

原因是匹配分数和被聚合内容可以使用不同的线性投影。

### 1. Query：匹配的左侧表示

Query 由当前位置表示投影得到，并参与和所有可见 Key 的点积。投影矩阵通过训练学习匹配模式。

### 2. Key：匹配的右侧表示

Key 由各位置表示投影得到，与 Query 的维度相同，二者的点积用于计算匹配分数。

### 3. Value：被聚合的表示

softmax 权重作用在 Value 上，而不是 Key 上，因此匹配空间和输出内容空间可以不同。

### 匹配投影与内容投影怎样联合学习

Q/K/V 投影使模型可以：
- 用 Query 与 Key 的投影坐标计算分数
- 用独立的 Value 投影形成输出内容
- 在固定维度下联合训练匹配与聚合参数

训练时，匹配投影和内容投影根据同一任务损失联合更新。

### 从相关检测的内积到 Q/K 匹配与 Value 聚合 {#correlation-and-qk}

[1.6 的相关检测器](../01_dsp/06_signal_detection.md#_2-相关检测器-correlation-detector)把观测与已知模板做内积，再按阈值判决。Q/K 也计算内积，但投影可由训练得到，分数之后还要归一化并聚合另一组 Value：

| 比较项 | 相关检测 | 注意力 |
|---|---|---|
| 匹配对象 | 观测与指定波形模板；复数信号使用共轭 | Query 与可见 Key 的投影表示 |
| 分数之后 | 按观测模型构造统计量并设阈值 | 沿 Key 轴做 softmax，再加权 Value |
| 输出 | 接受／拒绝或随时延变化的相关响应 | 供后续层使用的新向量 |

先人为指定实数 Q/K/V，观察点积、余弦与输出内容的区别：

```python
import numpy as np

matching_query = np.array([1., 0.])
matching_keys = np.array([[1., 0.], [0., 1.], [10., 0.]])
matching_values = np.array([[0., 1.], [1., 0.], [.5, .5]])
dot_scores = matching_keys @ matching_query
cosine_scores = dot_scores / (np.linalg.norm(matching_keys, axis=1) * np.linalg.norm(matching_query))
scaled = dot_scores / np.sqrt(matching_query.size)
attention_weights = np.exp(scaled - scaled.max())
attention_weights /= attention_weights.sum()
matching_output = attention_weights @ matching_values
changed_output = attention_weights @ matching_values[::-1]
print("dot / cosine:", dot_scores, cosine_scores)
print("weights / output / changed values:", attention_weights, matching_output, changed_output)
```

第一与第三个 Key 方向相同，余弦都是 1；第三个 Key 的范数较大，点积为 10，因此得到更大的注意力权重。只交换 Value 的内容，权重保持不变，输出却改变，说明“用于匹配什么”与“取回什么内容”是两个计算角色。本例没有学习投影，也没有验证检测性能；相关检测的最优性依赖其信号与噪声假设，不能由共同使用内积直接转给注意力。

---

## 自注意力的计算步骤

### 1. Q/K 点积生成位置间分数矩阵

$$\mathbf S=\mathbf Q\mathbf K^{\mathsf T}\in\mathbb R^{n\times n}$$

**含义：** 当前位置与其他位置的匹配程度。

点积分数同时受方向和向量范数影响。分数越大只表示当前参数化下 softmax 前的匹配值越大，不能直接解释为语义更相似或对最终输出更重要。

### 2. 缩放分数并沿 Key 轴归一化

$$
\mathbf A=\operatorname{softmax}_{\text{key}}
\left(\frac{\mathbf S}{\sqrt{d_k}}\right)
\in\mathbb R^{n\times n}
$$

**含义：** 把每行分数变成非负且和为 1 的聚合权重。它在数学形式上类似离散分布，但不是校准后的事件概率。

热力图显示这些聚合系数。分析某个输入对最终预测的因果影响，还需要遮挡、替换等干预实验。

除以 $\sqrt{d_k}$ 用于在常见初始化假设下控制点积分数尺度。

### 为什么要除以 $\sqrt{d_k}$？

若 query 和 key 的各维近似独立、均值接近 0 且方差相近，点积方差会随 $d_k$ 增长。这样一来，softmax 的输入就容易变得非常尖锐：
- 最大值对应的位置权重接近 1
- 其他位置权重接近 0
- softmax 在大幅值区域的梯度可能变小

除以 $\sqrt{d_k}$ 的作用，就是把分数重新压回一个更稳定的量级，让 softmax 不至于过早饱和。

第 2 章介绍的数值尺度控制，在这里具体表现为点积分数的缩放。

### 3. 权重矩阵乘 Value 得到输出表示

$$\mathbf O=\mathbf A\mathbf V\in\mathbb R^{n\times d_v}$$

**含义：** 按照当前行的归一化系数，对可见位置的 Value 做加权求和。

每行输出都是可见位置的 Value 向量的加权和。

---

## Mask 为什么重要？

全注意力允许任意位置建立直接计算路径；Mask 会删除其中不符合任务约束的连接。

### 1. Padding Mask

有些序列长度不一致，需要补齐空白位置。padding mask 的作用是告诉模型：
- 这些补齐位置不是真实内容
- 计算注意力时不把它们作为有效 Key

### 2. Causal Mask

在语言生成任务里，模型预测当前位置时不能偷看未来 token。

训练 next-token prediction 时，位置 $t$ 的表示只能利用当前位置及其之前的输入表示，并预测相应的后继目标；具体索引取决于输入与标签是否做了移位。

因果 Mask 防止训练时从未来输入泄漏目标信息，是自回归 Transformer 的结构约束之一。

---

## 为什么自注意力更适合长依赖和并行训练？

### 1. 长距离依赖路径更短

RNN 中，前后两个位置要通过很多时间步逐步传播信息；距离越远，信息越容易衰减。

在未被 Mask 屏蔽的全注意力层中，任意两个位置可通过一次聚合交互。

### 2. 训练时批量计算所有位置的注意力

RNN 的状态更新沿时间步串行；自注意力在训练时可批量计算所有位置。标准注意力同时要存储 $n\times n$ 分数矩阵，自回归解码也仍按输出位置串行。

### 3. 聚合权重随当前输入变化

卷积预设局部连接，RNN 预设状态递推，自注意力的聚合权重随输入变化。三者的效果取决于任务结构、数据与计算预算。

### 4. 重复 block 便于矩阵化与分布式计算

重复的 Transformer block 适合矩阵化和分布式实现，但扩大模型是否带来收益仍取决于数据、优化、硬件利用率和目标任务。

---

## 与向量空间和线性代数的联系

从线性代数角度看，自注意力并不神秘：
- $\mathbf Q\mathbf K^{\mathsf T}$ 是 Query—Key 点积分数矩阵
- softmax 沿 Key 轴把分数变成归一化权重
- 权重矩阵再去乘 $V$，得到新的线性组合

给定权重矩阵 $\mathbf A$ 时，输出是 Value 的线性组合；由于 $\mathbf A$ 本身由输入经投影和 softmax 得到，完整注意力映射不是固定线性算子。

和固定卷积核不同，注意力的聚合系数会随输入变化；Q/K/V 投影参数本身仍是训练后固定的模型参数。

---

## 实验：观察各头的 Query—Key 权重矩阵

实验使用合成序列与预设投影计算前向结果。热力图显示归一化聚合系数；分析某个位置对预测的影响，还需改变输入并比较输出。

![Self-Attention Visualization](/assets/ch04_self_attention.png)

*图4.1：每一行对应一个 Query，每一列对应一个 Key，颜色表示归一化权重。先比较各头同一行的权重，再查看平均权重与权重分布。*

**代码文件：** [`code/ch04_transformer/self_attention.py`](../../code/ch04_transformer/self_attention.py)  
**运行方式：** `python code/ch04_transformer/self_attention.py`

---

## 实验：比较缩放前后的分数与权重分布

除了基本的注意力热力图，本章还提供一个更聚焦的问题实验：为什么注意力分数必须除以 $\sqrt{d_k}$？

- **代码实验：** [`code/ch04_transformer/scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py)
- **作用：** 展示维度增大时，未缩放点积如何让 softmax 变得过尖，而缩放后分数分布更稳定

![Scaled Attention](/assets/ch04_scaled_attention.png)

*图4.3：缩放前后的点积分数与 softmax 权重分布，观察 `sqrt(d_k)` 怎样控制分数尺度。*

**代码文件：** [`code/ch04_transformer/scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py)  
**运行方式：** `python code/ch04_transformer/scaled_attention_demo.py`

---

## 本节小结

一次自注意力计算包括：
- 用 Q / K / V 把检索、匹配、内容聚合分开
- 用缩放稳定 softmax 的数值范围
- 用 mask 控制信息是否允许流动
- 在 Mask 允许的连接上聚合，训练时可并行处理已知序列位置

全注意力可让远距离的可见位置直接交互；标准分数矩阵随序列长度二次增长。自回归生成时，下一个 token 仍依赖已有前缀，需要逐步产生；训练并行与生成时序分别看待。模型效果还依赖目标、数据、优化和推理系统。

---

**下一节：** [4.2 多头注意力](02_multihead.md)
