# 2.7 决策树与随机森林

## 递归分裂与多棵树的预测聚合

决策树通过递归分割特征空间来做预测；随机森林通过样本与特征随机化降低树之间的相关性，并用多棵树的聚合降低方差。

需要逐步检查阈值如何选择分支时，运行[树节点与递归预测专题](extensions/tree_data_structures.md)的独立示例，保存一个样本的判断路径。

### 决策树（Decision Tree）

**思想：** 通过一系列的"是/否"问题递归地分割数据，直到每个区域内的数据足够纯净。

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

### 随机森林（Random Forest）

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

## 决策树 vs 随机森林

| 方面 | 决策树 | 随机森林 |
|------|--------|---------|
| **模型** | 单个树 | 多个树的集合 |
| **方差** | 深树可能对训练样本变化敏感 | 聚合通常降低单棵深树的方差 |
| **可解释性** | 浅树可直接查看规则，深树仍可能难以解释 | 单棵树规则很多，通常需要整体或局部解释工具 |
| **计算成本** | 取决于样本、特征、深度和实现 | 还随树数量增长，但可并行训练或预测 |
| **泛化结果** | 取决于剪枝、深度和数据 | 常优于未约束单树，但必须通过独立验证确认 |
| **特征重要性** | 基于不纯度下降的统计可能偏向候选切分更多的特征，相关特征也会分摊贡献 | 聚合后仍需检查上述问题；本节简化脚本未实现重要性计算 |

概率聚合与不纯度重要性的实现区别见 [scikit-learn 森林说明](https://scikit-learn.org/stable/modules/ensemble.html#forest)。

## 样本随机化与预测聚合怎样降低方差

随机森林通过 Bootstrap 采样和随机选择候选特征，使各棵树产生差异。对预测取平均或投票，通常可以降低单棵深树的方差。树之间仍可能相关，随机化只能降低相关性，不能保证独立。

**数学解释：**
在一个简化分析中，假设每棵树的错误率均为 $\epsilon$，树之间独立且 $B$ 为奇数，则多数投票出错的概率为：

$$P(\text{error}) = \sum_{k > B/2}^{B} \binom{B}{k} \epsilon^k (1-\epsilon)^{B-k}$$

当 $\epsilon < 0.5$ 时，该概率随 $B$ 增大而下降。真实随机森林不满足完全独立假设，因此实际效果应以验证集为准。

## 实验：比较单树与森林的决策边界和测试准确率

脚本在同一批训练数据上拟合单树与森林，用另外生成的测试数据报告准确率。单树深度为 12；森林使用 41 棵深度最多为 6 的树，每个节点随机选一个候选特征。因此该图比较两个完整配置，不能把差异全部归因于增加树数量。

![Decision Tree and Random Forest](/assets/ch02_decision_tree_random_forest.png)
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

## 递归分裂与梯度训练分别怎样学习参数

决策树和神经网络都能用于分类或回归，但训练机制不同：

| 决策树 / 随机森林 | 神经网络 |
|---|---|
| 递归选择特征和阈值 | 通过反向传播联合更新参数 |
| 形成分段、轴对齐的区域 | 学习连续的多层表示 |
| 适合表格特征，也能给出分裂规则 | 常用于图像、音频和文本等高维输入 |

随机森林中的树用随机样本和特征训练，再对最终预测投票或平均。注意力头在同一网络中联合训练，聚合结果经过拼接与线性投影合并，二者的参数学习和输出合并方式各不相同。

实际项目中，可以把树模型作为表格任务的基线，再根据数据类型、指标和部署约束判断是否需要神经网络。

---

## 本节小结

- 决策树用特征和阈值递归划分样本空间。
- 随机森林通过树之间的差异和预测聚合降低方差，但不能保证一定优于单树。
- 树模型与 Transformer 的训练机制不同，不需要用随机森林解释多头注意力。

---

**下一章：** 阅读 [第3章：深度学习快速入门](../03_deep_learning_fast/README.md)
