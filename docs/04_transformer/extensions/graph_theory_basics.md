# 专题：用连接图检查注意力的可见范围与消息传递

**前置阅读：** [4.1 自注意力](../01_attention.md)。本专题检查哪些位置能够传递 Value，以及改变连接或消息内容后哪些输出随之变化。

---

## 把位置、连接和聚合权重画成图 {#为什么需要理解图论}

Transformer 中的注意力机制可以从**图结构**视角理解：
- 每个 token 是一个**节点**
- token 之间的注意力权重是**边的权重**
- 注意力计算可类比为在图上进行的**加权消息传递**

这里的图论是辅助视角，不是说 Transformer 必须按图神经网络来实现。它的作用是帮助理解 token 之间如何建立关系和聚合信息。

---

## 节点、方向和边权怎样对应一次聚合

把 token 位置作为节点。若位置 i 读取位置 j 的值，就画消息方向 j→i；注意力矩阵 A 的第 i 行记录接收位置 i 对各来源 j 的权重。这样，输出是各来源 Value 的加权和，而不是沿边执行搜索算法。

Mask 决定哪些边存在，权重决定允许边上的聚合比例。因果注意力包含自连接与从历史到当前位置的边；全注意力允许所有位置相互读取。换一种图绘制方向时，应同时说明行列约定，不能把接收者和来源对调。

树的单次预测与整树遍历的区别见[递归预测专题](../../02_optimization/extensions/tree_data_structures.md)。理解本页无需先实现 DFS/BFS。对于无向、非负加权图，拉普拉斯的对称半正定性质有相应条件；注意力通常形成有向边权，不能直接套用这些性质。

## 区分操作依赖图与 token 连接图 {#图在神经网络中的应用}

<span id="_1-计算图-computational-graph"></span>
<span id="_2-图神经网络-gnn"></span>
<span id="_3-注意力机制作为图"></span>

计算图以运算为节点，边表示张量依赖；本页以 token 位置为节点，边表示一次注意力聚合允许的信息来源。图神经网络也可以按邻接关系聚合，但其连接、权重和更新规则由具体模型定义。这里仅借助图检查信息路径，不另行推导 GNN 或重复 [4.1 的注意力计算](../01_attention.md)。

---

## 图路径与序列距离怎样区分

在注意力计算图中，“图路径长度”和“token 索引距离”是不同概念。全注意力的图路径可为 1，但序列相对位置仍需由位置表示或 Mask 提供。比较 RNN、局部卷积与注意力的路径见 [3.6](../../03_deep_learning_fast/06_why_transformer_better.md)。

## 与 Transformer 的连接

### 用边权矩阵观察消息从哪里来

[4.1](../01_attention.md)计算得到的行归一化矩阵可看作边权 A，输出为 AV。这里观察连接与聚合，Q/K/V 的形成、缩放与 softmax 不再推导一次。

### 多头注意力作为多个图

每个头会计算自己的边权矩阵，但不同头可能相似或冗余，不能预设它们必然捕捉不同关系。

### 位置编码与图距离

相对位置偏置可直接向边分数加入距离信息；绝对位置编码则先修改节点输入表示，二者不能统一等同为“图距离编码”。

---

## 改变一条连接后，哪些位置的输出会变化

从仓库根目录运行下面的 Python 示例，复用第 4 章实现。三组 Q/K/V 都固定，不训练参数；每行至少保留一个可见 Key。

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
blocked_mask[2, 0] = -np.inf  # 删除消息方向 0→2，而非 2→0
blocked, blocked_weights = scaled_dot_product_attention(q, k, v, blocked_mask)
changed_v = v.copy()
changed_v[0, 0] += 10
changed, _ = scaled_dot_product_attention(q, k, changed_v, blocked_mask)
assert blocked_weights[2, 0] == 0
assert np.allclose(baseline[:2], blocked[:2])
assert not np.allclose(baseline[2], blocked[2])
assert np.allclose(changed[2], blocked[2])
print("原始权重", weights)
print("删边后的权重", blocked_weights)
print("原始、删边、再改变来源 Value 的输出", baseline, blocked, changed)
```

删边只改变接收位置 2 的这一行，并重新归一化剩余权重。随后改变来源 0 的 Value，位置 2 因已屏蔽该来源而保持不变，其他接收位置仍可变化。这里固定 Q/K，只检查 Value 消息路径；改变完整输入 token 还可能改变匹配分数。

保存三组权重与输出，再将删除位置改成 `[0, 2]`，解释消息方向如何反转。完成标准是能区分接收行、来源列，以及删连接和改消息这两种操作。

## 代码实验

- **代码文件：** [`code/ch04_transformer/graph_theory_demo.py`](../../../code/ch04_transformer/graph_theory_demo.py)
- **运行方式：** `python code/ch04_transformer/graph_theory_demo.py`

![Graph Theory](/assets/ch04_graph_theory.png)

*图E4.1（选读）：脚本附带的一般图表示和遍历示意；理解下面的注意力连接图无需先实现遍历。*

![Attention as Graph](/assets/ch04_attention_graph.png)

*图E4.2：左图箭头从 Value 来源指向接收位置，仅显示权重大于 0.1 的边；右图逐行展示完整权重。阈值只用于绘图，不是模型 Mask。对照两图查看高权重连接。*

这里的边表示聚合路径。判断某个 token 对输出的影响，需要改变或移除该输入并比较预测；图中的边权本身是模型内部的计算系数。

---

## 与后续章节的连接

- **4.1-4.4**：注意力机制作为图的应用
- **第5-8章（LLM）**：计算图和消息传递
- **扩展**：图神经网络（GNN）、知识图谱
