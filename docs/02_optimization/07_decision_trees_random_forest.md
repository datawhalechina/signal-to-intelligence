# 2.7 决策树与随机森林

**核心问题：** 怎样用一串阈值判断做预测，多棵树的结果怎样合在一起？

拿到一条设备读数，可以先问振动是否超过某个值，再根据答案决定要不要检查温度。把每一步的判断连起来，就是一条从根节点到叶节点的路径。先跟一条样本走完整条路径，再比较一棵树和多棵树组合后的预测。

<a id="递归分裂与多棵树的预测聚合" name="递归分裂与多棵树的预测聚合"></a>

## 从单树分裂到森林聚合

需要逐步检查阈值如何选择分支时，运行[沿树节点检查递归预测](extensions/tree_data_structures.md)的独立示例，保存一个样本的判断路径。

<a id="决策树-decision-tree" name="决策树-decision-tree"></a>

### 单树怎样选择阈值

**思想：** 按一串阈值判断递归划分数据；如果达到最大深度、样本太少或找不到有效分裂，就停止分裂，即使叶子里还混有多个类别。

**构建过程：**
1. 在候选特征和阈值中，按当前分裂准则选择得分最好的分割
2. 将数据分为左右两个子集
3. 递归地对子集进行分割
4. 直到达到停止条件（最大深度、最小样本数等）

**分割标准：基尼不纯度（Gini Impurity）**

$$\text{Gini}(S) = 1 - \sum_{c=1}^{C} p_c^2$$

其中 $p_c$ 是类别 $c$ 在集合 $S$ 中的比例。

- **纯节点**（只有一个类别）：Gini = 0
- **混合节点**（多个类别）：Gini > 0

**最佳分割：** 选择使加权Gini最小的分割

$$\text{Gini}_{\text{split}} = \frac{|S_L|}{|S|} \text{Gini}(S_L) + \frac{|S_R|}{|S|} \text{Gini}(S_R)$$

<a id="随机森林-random-forest" name="随机森林-random-forest"></a>

### 森林怎样训练多棵树并平均预测

**思想：** 通过 Bootstrap 采样和特征随机性，训练多个决策树，再用投票或平均完成预测。

**构建过程：**
1. 对原始数据进行Bootstrap采样（有放回地随机抽样）
2. 对每个Bootstrap样本训练一个决策树
3. 在每个节点，随机选择特征子集进行分割
4. 重复 $B$ 次；本节默认脚本使用 41 棵树

**预测：**
- **分类**：多数投票或平均类别概率
- **回归**：平均值

$$\hat{y} = \frac{1}{B} \sum_{b=1}^{B} \hat{y}_b$$

分类也可以先平均各树的类别概率，再取最大概率类别。本节二分类脚本采用这种方式：叶节点返回类别 1 的样本比例，森林取均值，最后以 `> 0.5` 转为类别。它与先把每棵树转为硬标签再投票可能不同；例如三棵树输出 `0.49、0.49、1.0`，硬投票选类别 0，平均概率约为 0.66，选类别 1。

<span id="决策树-vs-随机森林"></span>
<span id="样本随机化与预测聚合怎样降低方差"></span>

Bootstrap 与候选特征随机化让各棵树产生差异；对相关性较低的预测取平均，通常能比单棵深树降低方差。代价是训练和预测要处理更多树，测试表现仍由独立数据判断。若要解释特征重要性，需另外核对计算方式；本节简化脚本不提供该指标。

<details>
<summary>选读：独立硬投票的错误率怎样计算</summary>

在一个简化分析中，假设每棵树的错误率均为 $\epsilon$，树之间独立且 $B$ 为奇数，则多数投票出错的概率为：

$P(\text{error}) = \sum_{k > B/2}^{B} \binom{B}{k} \epsilon^k (1-\epsilon)^{B-k}$

当 $\epsilon < 0.5$ 时，该概率随 $B$ 增大而下降。这里计算的是独立分类器的硬投票，不是本节脚本的平均概率。实际的树彼此可能相关，效果应以独立数据为准。

</details>

## 实验：比较单树与森林的决策边界和测试准确率

脚本在同一批训练数据上拟合单树与森林，用另外生成的测试数据报告准确率。单树深度为 12；森林使用 41 棵深度最多为 6 的树，每个节点随机选一个候选特征。因此该图比较两个完整配置，不能把差异全部归因于增加树数量。

![Decision Tree and Random Forest](../../assets/ch02_decision_tree_random_forest.png)
**代码文件：** [`code/ch02_optimization/decision_tree_random_forest.py`](../../code/ch02_optimization/decision_tree_random_forest.py)  
**运行方式：** `python code/ch02_optimization/decision_tree_random_forest.py`

*图2.7：单棵决策树与随机森林在同一带噪分类数据上的决策边界。对照分区与样本点，再比较标题中的训练准确率、测试准确率和二者差值。*

### 用验证数据选择树深度，再报告一次测试结果

在仓库根目录运行以下代码，固定训练、验证和测试数据，只比较两个树深度：

```python
import importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location(
    "tree_demo", "code/ch02_optimization/decision_tree_random_forest.py"
)
tree_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tree_demo)
train_x, train_y = tree_demo.generate_xor_data(220, seed=42)
validation_x, validation_y = tree_demo.generate_xor_data(400, seed=44)
test_x, test_y = tree_demo.generate_xor_data(1200, seed=43)
depth_candidates, depth_models = [], []
for depth in (3, 12):
    model = tree_demo.SimpleDecisionTree(max_depth=depth, random_state=42)
    model.fit(train_x, train_y)
    depth_candidates.append({
        "depth": depth,
        "train_accuracy": float(np.mean((model.predict(train_x) > 0.5) == train_y)),
        "validation_accuracy": float(np.mean(
            (model.predict(validation_x) > 0.5) == validation_y)),
    })
    depth_models.append(model)
selected_depth_index = max(
    range(len(depth_candidates)),
    key=lambda i: depth_candidates[i]["validation_accuracy"],
)
selected_test_accuracy = float(np.mean(
    (depth_models[selected_depth_index].predict(test_x) > 0.5) == test_y
))
print(depth_candidates)
print("selected depth:", depth_candidates[selected_depth_index]["depth"])
print("selected test accuracy:", selected_test_accuracy)
```

完成标准：保存两个候选的训练／验证准确率、选定深度和一次测试准确率。并列时选择候选顺序中较早的深度；不按测试分数重新选择。观察深树的训练优势能否保留到验证集，再解释默认图中单树和森林同时改变了哪些配置。

<span id="递归分裂与梯度训练分别怎样学习参数"></span>
<span id="本节小结"></span>

决策树逐次选择特征和阈值；下一章的神经网络通过反向传播联合更新表示与预测参数。两者可以用同一任务指标比较，不需要把森林中的树对应到注意力头。

**下一章：** 阅读 [第3章：深度学习快速入门](../03_deep_learning_fast/README.md)
