# 2.6 支持向量机与核方法

**核心问题：** 如何用间隔和核函数构造分类边界？

---

## 线性 SVM

线性支持向量机寻找决策边界 $w^Tx+b=0$，并用正则化与 Hinge 损失平衡间隔和训练误差：

$$
\min_{w,b}\frac{1}{2}\lVert w\rVert^2
+C\sum_{i=1}^{n}\max(0,1-y_i(w^Tx_i+b))
$$

$C$ 较大时更重视训练误差，较小时允许更多间隔违反以换取更强正则化。对偶解中系数非零的训练样本称为支持向量；软间隔下，它们可以位于间隔边界或违反间隔，而不只是几何上离决策面最近的点。

若将目标改写为平均 Hinge 损失加 $\tfrac\lambda2\lVert w\rVert^2$，与上式等价的系数关系为 $C=1/(n\lambda)$，其中 $n$ 为训练样本数。增大 $\lambda$ 增强正则化，方向与增大 $C$ 相反。下面 NumPy 更新使用 `regularization` 表示 $\lambda$，SVC 对照使用 `C`。

## 核方法

核函数计算某个特征空间中的内积：

$$
K(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle
$$

算法只计算 $K$，无需显式构造 $\phi(x)$。常见选择包括：

| 核函数 | 公式 | 主要参数 |
|---|---|---|
| 线性核 | $x_i^Tx_j$ | $C$ |
| 多项式核 | $(x_i^Tx_j+c)^d$ | 次数 $d$、常数 $c$ |
| RBF 核 | $\exp(-\gamma\lVert x_i-x_j\rVert^2)$ | 宽度 $\gamma$ |

使用核函数后，预测可写为：

$$
\hat y=\operatorname{sign}\left(\sum_i\alpha_i y_iK(x_i,x)+b\right)
$$

只有支持向量对应的系数通常非零。核技巧避免显式展开高维特征，但训练和预测仍可能随样本数增加而变慢。

## 线性核还是 RBF 核

| 情况 | 可先尝试 |
|---|---|
| 高维稀疏特征或近似线性边界 | 线性 SVM |
| 中小规模、边界明显非线性 | RBF 核 SVM |
| 样本很多、需低延迟预测 | 线性模型或其他可扩展基线 |

特征缩放会影响距离和间隔，应把标准化放进训练管线，并只用训练数据拟合缩放参数。$C$ 和 $\gamma$ 应通过交叉验证选择。

---

## 核函数与神经网络怎样构造非线性表示

核 SVM 使用预先选择的核定义相似度；神经网络通过训练学习多层特征变换。二者都能形成非线性决策边界，但参数化方式、优化方法和计算成本不同。

点积注意力使用可学习投影构造 Query、Key 和 Value，在序列内部计算聚合权重。核 SVM 则通过选定的核函数计算训练样本之间的相似度，用于确定分类边界。

---

## 默认实验：在同一批观测上检查目标与分类边界

NumPy 实验在同一批带噪同心圆上训练线性模型与 RBF 核展开，固定数据、正则系数和更新次数，绘制分类边界与包含正则项的训练目标。该入口只使用核心依赖。

![SVM Kernel Methods](/assets/ch02_svm_kernel.png)

*图2.6：同一批观测上的线性模型与 RBF 核展开；两条曲线分别是平均 Hinge 加线性／核空间正则项。分数来自训练数据，不是独立测试或支持向量统计。*

**代码文件：** [`code/ch02_optimization/svm_kernel.py`](../../code/ch02_optimization/svm_kernel.py)
**运行方式：** `python code/ch02_optimization/svm_kernel.py`

可用 `--regularization 0.2 --gamma 1.0` 改变目标与核宽度，记录训练曲线和边界变化；默认图会被覆盖，比较前先保留图片。

核展开使用带符号的系数 $\boldsymbol\beta$：$f(x)=\sum_i\beta_iK(x_i,x)+b$，正则项为 $\tfrac\lambda2\boldsymbol\beta^{\mathsf T}K\boldsymbol\beta$，相应梯度为 $\lambda K\boldsymbol\beta$。这里的系数已吸收标签符号，不直接当作上文对偶式的非负 $\alpha_i$。有限步梯度更新不提供精确支持向量计数，完整对照使用下一入口。

## 对照实践：按验证集选 C 与 gamma，再检查测试结果

安装轻量传统机器学习依赖后，显式运行 SVC 对照：

```bash
python -m pip install -e '.[classical]'
python code/ch02_optimization/svm_kernel.py --workflow \
  --output-dir data/generated/ch02_svc_comparison_01
```

输出目录必须是新目录，复跑时更换编号。该命令会在本机实际训练小型 SVC，不下载数据或模型。200 个合成观测按类别固定分为 120 个训练、40 个验证、40 个测试样本；两种核复用同一划分，标准化仅在训练集拟合。

线性核比较 `C ∈ {0.1, 1, 10}`；RBF 核还比较 `gamma ∈ {0.1, 0.5, 2}`。每类核只按验证准确率选择配置，并列时保留预先排序中较早的配置；随后报告所选配置的测试分数，不用测试分数反复选参。

输出 `metrics.json` 保存划分索引、候选训练／验证分数、选定配置的测试分数和支持向量数量；`comparison.png` 显示两种选定边界，空心圈标出同一批测试点。支持向量索引只对应训练样本。参数及计数定义见 [SVC 接口](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)，预处理划分原则见[数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。

完成标准：保存两种核的选定 `C`／`gamma`、训练／验证／测试准确率和支持向量数量，解释一个边界差异。检查候选表不含测试分数、支持向量均来自训练组；若要比较新参数，使用验证数据，最终测试只在配置冻结后报告。这是单次合成划分，不用于断言某种核对所有数据更好。

---

## 本节小结

- SVM 用间隔和损失共同确定分类边界。
- 核函数允许算法使用隐式特征空间，但不会消除样本规模带来的计算成本。
- 核方法、神经网络和注意力可以比较表示方式，不能当作同一种机制。

---

**下一节：** [2.7 决策树与随机森林](07_decision_trees_random_forest.md)
