# 4.1 自注意力机制

**核心问题：** 要为序列中的一个位置算出新向量，怎样决定从各个位置取多少信息？

假设一段序列有三个位置，每个位置用两个数表示：`[1, 0]`、`[0, 1]`、`[1, 1]`。现在只给最后一个位置算一个新向量。它可以用前两个位置的信息，也可以用自己的输入。问题是：这三份信息各占多少？

本例用**因果掩码（Mask）**规定读取范围：每个位置只能读自己和左边，所以最后一个位置可以读全部三个。接下来用最后位置的向量与三个来源分别打分，把分数变成权重，再按权重合成最后位置的新向量。

<span id="从状态递推到位置间直接聚合"></span>
<span id="rnn-和注意力怎样传递信息"></span>
<span id="每行权重怎样决定当前位置的输出"></span>

<a id="three-position-aggregation" name="three-position-aggregation"></a>

## 用三个位置手算最后一行输出

把三个输入向量按顺序排成三行，编号为 0、1、2。为方便手算，本例把投影设为单位矩阵，直接用输入向量作 Query、Key 和 Value。只算位置 2：用 `[1, 1]` 作 Query，与三行 Key 分别做点积，再用得到的权重加权三行 Value。

| 位置 2 的计算 | 结果 |
|---|---|
| 和三个 Key 做点积 | `[1, 1, 2]` |
| 除以 $\sqrt{2}$，沿三个来源做 softmax | 三个权重约为 `[0.2483, 0.2483, 0.5035]` |
| 用这三个权重加权三个 Value | 一个两维向量，约为 `[0.7517, 0.7517]` |

三个权重对应三个来源，和为 1；输出的两个数对应两个特征，和不必为 1，也不是词表概率。下面从仓库根目录运行，先复算这一行，再分别做两次只改一个条件的对照。

```python
import numpy as np
from notebooks.bootstrap import load_code_module

core = load_code_module("code/ch04_transformer/attention_core.py")
three_positions = np.array([[1., 0.], [0., 1.], [1., 1.]])
three_mask = core.causal_mask(len(three_positions))
three_output, three_weights = core.scaled_dot_product_attention(
    three_positions, three_positions, three_positions, three_mask
)
changed_positions = three_positions.copy()
changed_positions[2] = [3., 1.]
changed_output, changed_weights = core.scaled_dot_product_attention(
    changed_positions, changed_positions, changed_positions, three_mask
)
unmasked_output, unmasked_weights = core.scaled_dot_product_attention(
    three_positions, three_positions, three_positions
)
print("位置 2 的权重", three_weights[2])
print("位置 2 的输出", three_output[2])
print("只改输入：各位置的输出差", changed_output - three_output)
print("只去掉 Mask：位置 1 的权重", three_weights[1], unmasked_weights[1])
print("只去掉 Mask：位置 1 的输出", three_output[1], unmasked_output[1])
```


保持因果 Mask，只改位置 2 的输入，位置 0、1 的输出保持不变。恢复原输入，只去掉 Mask，位置 1 给位置 2 的权重从 0 变为约 0.4011。第一个对照检查未来输入能否影响当前输出，第二个对照检查读取范围本身的影响。

[3.6 结尾](../03_deep_learning_fast/06_why_transformer_better.md#本节小结)用同一组输入先问「哪些位置能影响当前输出」；这里接着算「能读到的各个位置占多少权重」。

<a id="q-k-点积、softmax-与-value-加权和" name="q-k-点积、softmax-与-value-加权和"></a>

## 把一行计算写成矩阵：点积、Mask 与聚合

<span id="自注意力的计算步骤"></span>
<span id="_1-q-k-点积生成位置间分数矩阵"></span>
<span id="_2-缩放分数并沿-key-轴归一化"></span>
<span id="_3-权重矩阵乘-value-得到输出表示"></span>

令输入为 $\mathbf X\in\mathbb R^{n\times d}$，单头投影得到 $\mathbf Q,\mathbf K\in\mathbb R^{n\times d_k}$ 与 $\mathbf V\in\mathbb R^{n\times d_v}$。对所有接收位置一次计算：

$$
\begin{aligned}
&\mathbf S=\mathbf Q\mathbf K^{\mathsf T}\in\mathbb R^{n\times n},\\
&\mathbf A=\operatorname{softmax}_{\text{key}}\left(\frac{\mathbf S}{\sqrt{d_k}}+\mathbf M\right)\in\mathbb R^{n\times n},\\
&\mathbf O=\mathbf A\mathbf V\in\mathbb R^{n\times d_v}.
\end{aligned}
$$

$\mathbf S$ 和 $\mathbf A$ 的行对应 Query，列对应来源 Key；若每行至少有一个可见 Key，归一化后每行权重和为 1。$\mathbf O$ 的行仍对应输出位置，列则变成特征通道。统一记号见[附录 A.7](../appendix/A_math_reference.md#a-7-transformer)。

点积同时受方向和范数影响，分数更高不能直接解释为语义更相似或对最终输出更重要。权重是聚合系数，不是校准后的事件概率。固定 $\mathbf A$ 时输出对 $\mathbf V$ 是线性组合；完整注意力的权重随输入改变，不是固定的线性滤波器。

<span id="与向量空间和线性代数的联系"></span>

<a id="mask-为什么重要" name="mask-为什么重要"></a>

### Mask 决定哪些来源能进入每一行

<span id="_1-padding-mask"></span>
<span id="_2-causal-mask"></span>

允许读取的位置通常取 $M_{ij}=0$，被屏蔽的位置在 softmax 前加 $-\infty$，或在数值范围合适的演示里加足够小的负数。**Padding Mask** 把补齐位置排除出有效 Key；**Causal Mask** 让位置 $i$ 只读取自身及过去的位置，防止预测后继 token 时读到未来输入。

<span id="为什么自注意力更适合长依赖和并行训练"></span>
<span id="_1-长距离依赖路径更短"></span>
<span id="_2-训练时批量计算所有位置的注意力"></span>
<span id="_3-聚合权重随当前输入变化"></span>
<span id="_4-重复-block-便于矩阵化与分布式计算"></span>

对已知训练输入，各行可以批量计算；自回归解码仍按输出位置串行。训练并行与生成时序分别看待，路径和资源代价回查 [3.6](../03_deep_learning_fast/06_why_transformer_better.md)，文本与视觉序列对照见 [4.4](04_architecture.md#同一注意力结构怎样处理文本与视觉-token)。

<span id="文本、图像-patch-与多模态序列中的位置交互"></span>

<a id="为什么需要-q-k-v" name="为什么需要-q-k-v"></a>

## 为什么匹配用 Q/K，取回内容却用 V

<span id="q、k、v、分数与掩码分别表示什么"></span>
<span id="_1-query-匹配的左侧表示"></span>
<span id="_2-key-匹配的右侧表示"></span>
<span id="_3-value-被聚合的表示"></span>
<span id="匹配投影与内容投影怎样联合学习"></span>

跟着位置 $i$ 看两步：**先打分**，用这个位置的 Query 和各个可见位置的 Key 比较。**再取内容**，把分数归一化为权重，用这些权重加权各个位置的 Value。用来判断“该看谁”的特征，可以和“从那里取什么”的特征不同。

三位置算例把三组投影都设成了单位矩阵，方便手算。一般情况下，三组投影都直接作用于同一个输入 $\mathbf X$：

$$
\mathbf Q=\mathbf X\mathbf W_Q,\qquad
\mathbf K=\mathbf X\mathbf W_K,\qquad
\mathbf V=\mathbf X\mathbf W_V.
$$

三组映射可以不同，并由同一个任务损失联合更新。到了 [4.2](02_multihead.md)，每个头仍直接从同一 $\mathbf X$ 计算自己的 Q、K、V。

<a id="correlation-and-qk" name="correlation-and-qk"></a>

### 从相关检测的内积到 Q/K 匹配与 Value 聚合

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

<a id="为什么要除以-sqrt-d-k" name="为什么要除以-sqrt-d-k"></a>

## 为什么要缩放点积分数

<span id="实验-比较缩放前后的分数与权重分布"></span>

在 Q/K 各维近似独立、零均值、方差相近的初始化条件下，点积方差随 $d_k$ 增长。除以 $\sqrt{d_k}$ 控制分数尺度，减少 softmax 在训练初始阶段过度集中的可能；它不是在所有参数和输入下都能保证权重更平缓。

![缩放前后的点积分数与 softmax 权重](../../assets/ch04_scaled_attention.png)

*图 4.1：比较不同维度下的分数与权重分布。这里检查缩放对数值的影响，不评价任务准确率。*

运行 `python code/ch04_transformer/scaled_attention_demo.py`。对照同一维度下缩放前后的分数方差与 softmax 峰值，再看维度变化后两组如何分离。

<span id="实验-观察各头的-query—key-权重矩阵"></span>
<span id="本节小结"></span>

[4.2 的各头权重对照](02_multihead.md#实验-修改一个输入维度-比较各头权重)用同一输入展示不同的权重矩阵。

**下一节：** [4.2 多头注意力](02_multihead.md)
