# 4.2 多头注意力

**核心问题：** 同一输入怎样经过多组 Q/K/V 投影，并合成为一层输出？

沿用 [4.1 的三个输入向量](01_attention.md#three-position-aggregation)，但这里每个位置都能读取全部输入。两次计算都用相同的投影：第 0 个头只取各位置的第一个特征，第 1 个头只取第二个特征。只把位置 0 从 `[1, 0]` 改成 `[2, 0]`，比较位置 2 的两个头怎样给位置 0 打分。

<span id="同一输入怎样产生多组注意力权重"></span>
<span id="head、投影空间、拼接与输出投影"></span>
<span id="局部位置、远距离依赖与跨模态交互"></span>
<span id="单头与多头的差异"></span>

## 各头投影、分别聚合，再拼接输出

<span id="单头输出怎样拼接并乘输出矩阵"></span>
<span id="从输入投影到多头输出的计算顺序"></span>
<span id="多组投影怎样组织上下文表示"></span>

这里讲的是**自注意力**。给定同一个 $\mathbf X\in\mathbb R^{n\times d}$，第 $r$ 个头直接从 $\mathbf X$ 投影：

$$
\mathbf Q_r=\mathbf X\mathbf W_Q^{(r)},\qquad
\mathbf K_r=\mathbf X\mathbf W_K^{(r)},\qquad
\mathbf V_r=\mathbf X\mathbf W_V^{(r)}.
$$

把这组已经投影好的 Q/K/V 交给 4.1 的单头运算。若有 Mask，把同一可见性约束作用到各头；下面省略 Mask 参数。

$$
\operatorname{head}_r=\operatorname{Attention}(\mathbf Q_r,\mathbf K_r,\mathbf V_r),
\qquad
\operatorname{MHA}(\mathbf X)
=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)\mathbf W_O.
$$

以 $d=32$、$h=4$、$d_k=d_v=8$ 为例：每个头有一张 $n\times n$ 的权重图和一组 $n\times8$ 的输出。拼接沿特征轴进行，得到 $n\times32$，再经 $\mathbf W_O$ 混合通道。实际代码可以先用大矩阵把各头一起投影，再按列拆开；这与逐头从 $\mathbf X$ 投影是同一计算。统一记号见[附录 A.7](../appendix/A_math_reference.md#a-7-transformer)。

![多头注意力的投影、并行聚合与融合过程](../public/diagrams/ch04-multihead-attention.svg)

*图 4.2-1：各头共享输入，分别计算；最后拼接的是各头输出，不是各头的权重矩阵。*

## 实验：修改一个输入维度，比较各头权重

用 4.1 的三个向量，但改成两个各一维的头。这里用**双向可见范围**，两次运行采用同一设置，只改变位置 0 的第一个特征。单位矩阵的两列让两个头分别取到第一个和第二个特征；这是人为设计的对照。沿用的是输入，不是 4.1 的权重：本例的单头维度和读取范围都变了。

```python
import numpy as np
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch04_transformer/self_attention.py")
head_input = np.array([[[1., 0.], [0., 1.], [1., 1.]]])
w_q = w_k = w_v = np.eye(2)
w_o = np.array([[1., 0.5], [0., 1.]])

head_output, head_weights = demo.multi_head_attention(
    head_input, w_q, w_k, w_v, w_o, num_heads=2
)
head_values = (head_input @ w_v)[0]
head_concat = np.column_stack([
    head_weights[r] @ head_values[:, r] for r in range(2)
])

changed_head_input = head_input.copy()
changed_head_input[0, 0, 0] += 1
changed_head_output, changed_head_weights = demo.multi_head_attention(
    changed_head_input, w_q, w_k, w_v, w_o, num_heads=2
)

print("位置 2：两个头的权重", [weights[2] for weights in head_weights])
print("位置 2：拼接前的两个数 / 输出投影后的两个数", head_concat[2], head_output[2])
print("两头权重的最大变化", [
    np.max(np.abs(after - before))
    for before, after in zip(head_weights, changed_head_weights)
])
```

先看最后一行的两个变化量：第 0 头大于零，第 1 头为零。位置 2 的 Query 没动，但第 0 头在位置 0 看到的 Key 和 Value 都从 1 变成了 2；第 1 头读到的第二个特征仍为 0。

位置 2 在每个头里都有三个来源权重，却只取回一个数。拼接的是这两个取回的数。输出投影又将它们混合，所以第 1 头保持不变，最终输出的第二个特征仍可能变化。

### 看四头示例里的同一查询行

运行 `python code/ch04_transformer/self_attention.py --output data/generated/ch04/self_attention.png`，查看用预设投影生成的合成序列热力图。这个演示接收一条序列：输入形状是 `(1, 序列长度, 模型维度)`，输出形状是 `(序列长度, 模型维度)`。

![预设四头注意力的权重热力图](../../assets/ch04_self_attention.png)

*图 4.2-2：在各头图里对照同一个 Query 行；每一列是一个来源。平均权重图只能概览，不能替代逐头结果。*

<a id="多头注意力的代价与权衡" name="多头注意力的代价与权衡"></a>

## 不同投影带来什么，代价在哪里

<span id="投影矩阵怎样影响各头的聚合结果"></span>
<span id="_1-计算布局与实现成本"></span>
<span id="_2-头数与单头维度的取舍"></span>
<span id="_3-部分头可能退化"></span>
<span id="与多通道卷积的对照"></span>

CNN 用多个卷积核形成多个特征通道；多头注意力用多组投影形成多组内容相关的聚合。不同头的映射不要求正交或统计独立，也没有预设的语法或距离分工。本节的一维对照只能解释给定投影的行为；评估已训练模型中某个头的作用，需要受控移除并测量任务结果，不能只看热力图。

在模型维度 $d$ 固定、各头满足 $d_k=d_v=d/h$ 时，不计偏置，标准多头注意力的 Q/K/V 与输出投影参数量仍约为 $4d^2$。更多的头意味着更小的单头维度，但也意味着更多张各为 $n\times n$ 的权重图；实际计算和显存开销还取决于实现是否保存这些矩阵、如何布局和调度。

<span id="本节小结"></span>

**下一节：** [4.3 位置编码](03_positional_encoding.md)
