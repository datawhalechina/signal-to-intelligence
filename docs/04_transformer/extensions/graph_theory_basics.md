<a id="专题-用连接图检查注意力的可见范围与消息传递" name="专题-用连接图检查注意力的可见范围与消息传递"></a>

# 选读：用连接图检查注意力的可见范围与消息传递

**前置阅读：** [4.1 的三位置聚合](../01_attention.md#three-position-aggregation)。这次不屏蔽全部未来位置，只删掉一条连接：位置 0 的 Value 不能再传给位置 2。读前猜一下，反过来从位置 2 到位置 0 的连接还在不在？

<a id="为什么需要理解图论" name="为什么需要理解图论"></a>

## 矩阵的一格对应哪一条有向边

<span id="节点、方向和边权怎样对应一次聚合"></span>
<span id="图在神经网络中的应用"></span>
<span id="_1-计算图-computational-graph"></span>
<span id="_2-图神经网络-gnn"></span>
<span id="_3-注意力机制作为图"></span>
<span id="图路径与序列距离怎样区分"></span>
<span id="与-transformer-的连接"></span>
<span id="用边权矩阵观察消息从哪里来"></span>
<span id="多头注意力作为多个图"></span>
<span id="位置编码与图距离"></span>

按消息方向画图：若位置 i 读取位置 j 的 Value，就画 **j → i**；对应注意力矩阵的第 i 行、第 j 列。Mask 限制哪些边可以承载消息，权重决定各条边上消息的比例。两段序列位置相距很远，只要有一条允许的边，在这一层仍可直接聚合。

这张图以 token 位置为节点，和以运算为节点的计算图不同，也不需要对节点做 DFS 或 BFS。若要区分「沿规则取一条路径」和「遍历所有节点」，见[递归预测选读](../../02_optimization/extensions/tree_data_structures.md)。对于无向、非负加权图，图拉普拉斯的对称半正定性质有相应条件；这里的注意力是有方向的，不能直接套用。

<a id="改变一条连接后-哪些位置的输出会变化" name="改变一条连接后-哪些位置的输出会变化"></a>

## 选读练习：删一条边，再改来源的 Value

从仓库根目录运行。先计算原始输出，再固定 Q/K/V 只删一条边，最后保留删边后的 Mask、只改被屏蔽来源的 Value。每行至少留一个可见来源。

```python
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("ch04_core", "code/ch04_transformer/attention_core.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)
scaled_dot_product_attention = core.scaled_dot_product_attention

q = np.eye(3)
k = np.eye(3)
v = np.array([[1.0], [2.0], [4.0]])
mask = np.zeros((3, 3))
baseline, weights = scaled_dot_product_attention(q, k, v, mask)
blocked_mask = mask.copy()
receiver, source = 2, 0
blocked_mask[receiver, source] = -np.inf
other_rows = np.arange(len(q)) != receiver
blocked, blocked_weights = scaled_dot_product_attention(q, k, v, blocked_mask)
changed_v = v.copy()
changed_v[source, 0] += 10
changed, _ = scaled_dot_product_attention(q, k, changed_v, blocked_mask)
assert blocked_weights[receiver, source] == 0
assert np.allclose(baseline[other_rows], blocked[other_rows])
assert not np.allclose(baseline[receiver], blocked[receiver])
assert np.allclose(changed[receiver], blocked[receiver])
print("原始权重", weights)
print("删边后的权重", blocked_weights)
print("原始、删边、再改变来源 Value 的输出", baseline, blocked, changed)
```

默认删的是 **0 → 2**。只删边时，位置 2 的那一行重新归一化，位置 0、1 不变。随后改变位置 0 的 Value，位置 2 仍不变，因为它已经不能读取这个来源。在本例的初始全连接下，其他接收位置仍能读到这个 Value。

**完成标准：** 把设置改为 `receiver, source = 0, 2` 再运行。指出反转后哪一行重新归一化，以及最后一步为什么不改变该行的输出。改变完整输入 token 还可能改变 Q/K；本练习固定匹配向量，只检查 Value 的传递。

<a id="代码实验" name="代码实验"></a>

## 读图：高权重的边和 Mask 删除的边有什么不同

![Attention as Graph](../../../assets/ch04_attention_graph.png)

*左图的箭头从 Value 来源指向接收位置，只画权重大于 0.1 的边；右图逐行展示完整权重。绘图省略细边和 Mask 屏蔽连接是两回事。*

想重画可运行 [`graph_theory_demo.py`](../../../code/ch04_transformer/graph_theory_demo.py)：`python code/ch04_transformer/graph_theory_demo.py`。脚本还会生成[一般图表示与遍历示意](../../../assets/ch04_graph_theory.png)，本练习只需关注注意力连接图。

<span id="与后续章节的连接"></span>

**继续读：** [注意力变体的窗口对照](attention_variants.md#最低实践任务)把一次删一条边换成整条序列共享同一个读取窗口。
