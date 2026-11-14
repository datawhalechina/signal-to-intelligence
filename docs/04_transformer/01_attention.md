# 4.1 自注意力机制

**核心问题：** 自注意力如何计算位置间的加权聚合，它解决了什么问题，又有哪些边界？

---

## 技术背景

### 核心问题

RNN 用状态递推传播信息；全自注意力则为每个 Query 计算它与可见 Key 的分数，再用归一化权重聚合 Value。位置能否交互由 Mask 决定，因此“任意位置直接连接”只适用于未被屏蔽的全注意力。

### 关键概念

- **Query（Q）**：用于发起匹配的投影表示
- **Key（K）**：用于被匹配的投影表示
- **Value（V）**：被权重聚合的投影表示
- **Attention Score**：Q 和 K 的匹配程度
- **Attention Weight**：softmax 后得到的归一化聚合系数
- **Mask**：限制哪些 Query—Key 连接参与计算

### 应用场景

- 文本理解中的上下文建模
- 机器翻译中的对齐关系
- 长序列依赖建模
- 图像 patch 与多模态 token 的全局交互

---

## 注意力的计算直觉

对序列中的每个位置，自注意力都会产生一行权重。该行描述当前位置如何组合可见位置的 Value，而不是人类阅读时的“关注程度”，也不等同于某个 token 对最终预测的因果重要性。

与 RNN 沿时间步传递状态不同，训练阶段的全注意力可以一次计算整张分数矩阵；自回归推理仍需逐 token 生成。

---

## 数学表达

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

这里的 softmax 对每个 query 对应的 key 轴归一化，因此每一行权重之和为 1。完整的符号和带 Mask 公式见[附录 A.7](../appendix/A_math_reference.md#a7-transformer)。

这个公式可以拆成三步理解：
1. 用 $\mathbf Q\mathbf K^{\mathsf T}$ 计算 Query—Key 点积分数
2. 用 softmax 沿 Key 轴归一化分数
3. 用权重对 $\mathbf V$ 做加权求和，得到新的表示

---

## 为什么需要 Q / K / V？

一个常见问题是：为什么不直接让 token 两两比较，然后加权求和？为什么要专门拆成 Q、K、V 三个投影？

原因是匹配分数和被聚合内容可以使用不同的线性投影。

### 1. Query：匹配的左侧表示

Query 由当前位置表示投影得到，并参与和所有可见 Key 的点积。它不具有预先指定的“查询意图”，具体匹配模式由训练结果决定。

### 2. Key：匹配的右侧表示

Key 由各位置表示投影得到。数据库索引可作为记忆辅助，但注意力 Key 不是离散标识，也不保证唯一匹配。

### 3. Value：被聚合的表示

softmax 权重作用在 Value 上，而不是 Key 上，因此匹配空间和输出内容空间可以不同。

### 核心直觉

Q/K/V 投影使模型可以：
- 用 Query 与 Key 的投影坐标计算分数
- 用独立的 Value 投影形成输出内容
- 在固定维度下联合训练匹配与聚合参数

这使模型能够分别学习“如何匹配”和“聚合什么内容”。从工程角度看，Q/K/V 为这两步提供了不同接口。注意力权重可以用于观察模型的聚合位置，但不能单独作为因果解释。

---

## 自注意力的计算步骤

### 1. 计算相似度

$$\mathbf S=\mathbf Q\mathbf K^{\mathsf T}\in\mathbb R^{n\times n}$$

**含义：** 当前位置与其他位置的匹配程度。

点积分数同时受方向和向量范数影响。分数越大只表示当前参数化下 softmax 前的匹配值越大，不能直接解释为语义更相似或对最终输出更重要。

### 2. 缩放并归一化

$$
\mathbf A=\operatorname{softmax}_{\text{key}}
\left(\frac{\mathbf S}{\sqrt{d_k}}\right)
\in\mathbb R^{n\times n}
$$

**含义：** 把每行分数变成非负且和为 1 的聚合权重。它在数学形式上类似离散分布，但不是校准后的事件概率。

除以 $\sqrt{d_k}$ 用于在常见初始化假设下控制点积分数尺度。

### 为什么要除以 $\sqrt{d_k}$？

若 query 和 key 的各维近似独立、均值接近 0 且方差相近，点积方差会随 $d_k$ 增长。这样一来，softmax 的输入就容易变得非常尖锐：
- 最大值对应的位置权重接近 1
- 其他位置权重接近 0
- softmax 在大幅值区域的梯度可能变小

除以 $\sqrt{d_k}$ 的作用，就是把分数重新压回一个更稳定的量级，让 softmax 不至于过早饱和。

可以把它理解成：**在常见初始化假设下，维度越高，未缩放点积的方差越大，因此用 $\sqrt{d_k}$ 控制尺度。**

这个设计和第 2 章的数值稳定性是同一类问题：不是公式本身复杂，而是实现时必须控制数值尺度。

### 3. 加权求和

$$\mathbf O=\mathbf A\mathbf V\in\mathbb R^{n\times d_v}$$

**含义：** 按照当前行的归一化系数，对可见位置的 Value 做加权求和。

输出不是简单复制某一个 token，而是把多个相关位置的信息整合成当前位置的新表示。

---

## Mask 为什么重要？

全注意力允许任意位置建立直接计算路径；Mask 会删除其中不符合任务约束的连接。

这就需要 mask 来控制信息流方向。

### 1. Padding Mask

有些序列长度不一致，需要补齐空白位置。padding mask 的作用是告诉模型：
- 这些补齐位置不是真实内容
- 计算注意力时不把它们作为有效 Key

### 2. Causal Mask

在语言生成任务里，模型预测当前位置时不能偷看未来 token。

训练 next-token prediction 时，位置 $t$ 的表示只能利用当前位置及其之前的输入表示，并预测相应的后继目标；具体索引取决于输入与标签是否做了移位。

因果 Mask 防止训练时从未来输入泄漏目标信息，是自回归 Transformer 的结构约束之一。

换句话说，causal mask 不是一个可有可无的技巧，而是生成式建模目标的一部分。

---

## 为什么自注意力更适合长依赖和并行训练？

### 1. 长距离依赖路径更短

RNN 中，前后两个位置要通过很多时间步逐步传播信息；距离越远，信息越容易衰减。

在未被 Mask 屏蔽的全注意力层中，任意两个位置可通过一次聚合交互。

### 2. 可并行化

RNN 的状态更新沿时间步串行；自注意力在训练时可批量计算所有位置。标准注意力同时要存储 $n\times n$ 分数矩阵，自回归解码也仍按输出位置串行。

### 3. 动态上下文建模

卷积预设局部连接，RNN 预设状态递推，自注意力的聚合权重随输入变化。三者的效果取决于任务结构、数据与计算预算。

### 4. 更容易扩展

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

## 实验结果

![Self-Attention Visualization](/assets/ch04_self_attention.png)

*图4.1：自注意力权重可视化。每一行是一个 Query 对可见 Key 的归一化聚合系数。不同头的图形可以不同，但热力图不能单独证明句法关系或因果重要性。*

**代码文件：** [`code/ch04_transformer/self_attention.py`](../../code/ch04_transformer/self_attention.py)  
**运行方式：** `python code/ch04_transformer/self_attention.py`

---

## 实验延伸：缩放点积注意力

除了基本的注意力热力图，本章还提供一个更聚焦的问题实验：为什么注意力分数必须除以 $\sqrt{d_k}$？

- **代码实验：** [`code/ch04_transformer/scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py)
- **作用：** 展示维度增大时，未缩放点积如何让 softmax 变得过尖，而缩放后分数分布更稳定

![Scaled Attention](/assets/ch04_scaled_attention.png)

*图4.3：缩放前后注意力分数分布对比。展示 `sqrt(d_k)` 对训练稳定性的作用。*

**代码文件：** [`code/ch04_transformer/scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py)  
**运行方式：** `python code/ch04_transformer/scaled_attention_demo.py`

---

## 本节小结

自注意力机制的核心不是“加权平均”这么简单，而是：
- 用 Q / K / V 把检索、匹配、内容聚合分开
- 用缩放稳定 softmax 的数值范围
- 用 mask 控制信息是否允许流动
- 用全局并行关系建模替代串行递推

全注意力缩短了远距离位置的计算路径，训练时可并行计算序列位置；代价是标准分数矩阵随序列长度二次增长。现代 LLM 采用这一结构，还依赖因果目标、数据、优化和推理系统。

---

**下一节：** [4.2 多头注意力](02_multihead.md)
