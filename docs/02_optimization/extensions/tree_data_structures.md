<a id="专题-沿树节点检查递归预测" name="专题-沿树节点检查递归预测"></a>

# 选读：沿树节点检查递归预测

<span id="扩展-树数据结构基础"></span>

**前置阅读：** [2.7 决策树与随机森林](../07_decision_trees_random_forest.md)。正文解释怎样从数据选择分裂、怎样合并多棵树的预测；这里给定一棵树，核对单个样本实际经过的分支。

<a id="树的基本概念" name="树的基本概念"></a>

## 给定一棵树，怎样确定预测路径

<span id="什么是树"></span>
<span id="决策树的树结构"></span>

根节点是入口，内部节点保存特征索引和阈值，叶子保存类别或数值。根的深度为 0，每向下走一条边深度加 1；树高是最深叶子的深度。含 M 个节点的树有 M−1 条边，每个节点有唯一的根到节点路径。

<a id="树的遍历与预测" name="树的遍历与预测"></a>

### 一次预测只选择一条根到叶路径

<span id="预测过程"></span>
<span id="树的遍历方法"></span>

比较当前节点指定的特征，满足 `x[feature] <= threshold` 时向左，否则向右；到达叶子后返回结果。等于阈值也向左，与本章脚本一致。

一次预测只访问选中的路径。前序、中序和后序遍历按顺序访问整棵树，单次预测不等同于完整前序遍历。检查所有节点或序列化模型时才需要遍历两侧子树。

<a id="二叉树" name="二叉树"></a>

### 二叉树的深度怎样限制节点数

<span id="二叉树的定义"></span>
<span id="决策树与二叉树"></span>

二叉树中每个节点最多有两个子节点。本例使用二路阈值分裂；其他决策树也可使用多路分裂。记树高为最大深度 $h$。深度 $i$ 最多有 $2^i$ 个节点，整棵二叉树最多有 $2^{h+1}-1$ 个节点。

<a id="树的递归实现" name="树的递归实现"></a>

## 实验：沿节点走一遍，再改变阈值

<span id="节点定义"></span>
<span id="递归构建"></span>
<span id="递归预测"></span>

以下示例不依赖第三方库。树直接给定，没有拟合训练数据：根节点检查第一个特征，右子树再检查第二个特征。

```python
def predict_path(node, x):
    if node["type"] == "leaf":
        return node["value"], ()
    feature, threshold = node["feature"], node["threshold"]
    branch = "left" if x[feature] <= threshold else "right"
    value, path = predict_path(node[branch], x)
    return value, ((feature, threshold, branch),) + path


tree = {
    "type": "node", "feature": 0, "threshold": 5.0,
    "left": {"type": "leaf", "value": "A"},
    "right": {
        "type": "node", "feature": 1, "threshold": 3.0,
        "left": {"type": "leaf", "value": "C"},
        "right": {"type": "leaf", "value": "B"},
    },
}
for sample in ([5.0, 9.0], [6.0, 3.0], [6.0, 4.0]):
    print(sample, predict_path(tree, sample))
```

依次得到 A、C、B。第一个样本比较一次，另外两个样本各比较两次。路径中的 `(特征索引, 阈值, 分支)` 可逐项核查输出依据。

函数假设输入为合法、无环的有限树，内部节点有两个子树，样本包含所需的有限数值特征。它解释递归路径，不负责检查损坏模型、缺失值或部署输入。

<a id="树的剪枝" name="树的剪枝"></a>

### 改变阈值，比较边界两侧的路径

<span id="为什么需要剪枝"></span>
<span id="剪枝方法"></span>

**移动根阈值，检查哪些样本改走一条分支。** 保存上述三个样本的类别和路径，再把根阈值从 5.0 改成 6.0，重新预测。指出哪些样本不再访问第二个特征；再用阈值两侧和恰好相等的输入检查分支规则。修改阈值改变了规则，不是通过数据训练出来的改进。

需要研究树深和泛化时，运行正文的[决策树与森林脚本](../../../code/ch02_optimization/decision_tree_random_forest.py)，对照 `SimpleDecisionTree._best_split`、`_build_tree` 和 `_predict_sample`。该脚本在叶子返回二元标签均值，再按阈值分类；本页的字母叶子只用于路径演示。比较深度时用验证集选择配置，测试集报告最终结果；剪枝改变模型复杂度，是否改善预测由独立评价判断。

<a id="树的复杂度分析" name="树的复杂度分析"></a>

## 用节点数和路径长度分别计算开销

<span id="构建树的时间复杂度"></span>
<span id="查询树的时间复杂度"></span>
<span id="空间复杂度"></span>

树结构存储为 O(M)，单样本的分支判断为 O(h)，h 是树高。只有在树近似平衡等条件下，路径长度才通常随样本数的对数增长。

只返回预测值的递归实现需要 O(h) 调用栈。本例另记录路径：长度为 d 的路径在递归返回时反复拼接元组，总复制工作可达 O(d²)，返回路径占 O(d)。深树可改用迭代遍历和列表追加。训练成本还取决于样本、特征、候选阈值和停止条件，不能由预测路径推算。

<span id="相关资源"></span>

<span id="文件位置"></span>
<span id="相关主文档"></span>
<span id="相关扩展文档"></span>
<span id="代码实验"></span>
<span id="后续阅读建议"></span>

完成标准：根据节点和输入写出完整路径，解释边界值，区分“执行给定规则”和“从数据选择规则”。训练目标继续阅读 [2.7](../07_decision_trees_random_forest.md)，数据划分与选型回查 [2.1](../01_gradient_descent.md)。

**返回：** [第 2 章](../README.md)
