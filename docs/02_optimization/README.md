# 第 2 章：优化算法与传统机器学习

区分模型、目标函数、优化方法和验证指标，用传统机器学习建立可检查的基线。第 3—5 章继续用这套步骤训练网络：计算误差、更新参数，再检查独立测试结果。

![优化系统视角](/diagrams/ch02-optimization-system.svg)

*章节主图：数据经过模型得到预测，目标函数给出误差，优化器据此更新参数；验证集检查更新是否改善泛化结果。*

## 小节目录

先在 2.1 用线性模型跑通“预测、损失、梯度、更新、独立评价”，再比较优化器和监督模型；没有完整标签时，进入 2.8 的结构发现。

| 小节 | 要回答的问题 |
|---|---|
| [2.1 梯度下降](01_gradient_descent.md) | 怎样更新参数，并用验证集选择学习率、测试集评价结果？ |
| [2.2 自适应优化器](02_adaptive_optimizers.md) | 历史梯度怎样影响更新方向和步长？ |
| [2.3 优化器与模型的分工](03_optimization_and_traditional_ml.md) | 模型、损失、优化与训练系统分别改变什么？ |
| [2.4 数值方法](04_numerical_methods.md) | 浮点、条件数和梯度误差怎样影响计算？ |
| [2.5 线性与逻辑回归](05_linear_logistic_regression.md) | 怎样拟合连续值和类别概率？ |
| [2.6 SVM 与核方法](06_svm_kernel_methods.md) | 间隔和核函数怎样形成分类边界？ |
| [2.7 决策树与随机森林](07_decision_trees_random_forest.md) | 怎样递归分裂并组合多个预测？ |
| [2.8 从数据中发现结构](08_data_mining_patterns.md) | 表示与尺度怎样影响降维、聚类和异常分数？ |

## 最低实践任务

```bash
python code/ch02_optimization/linear_logistic_regression.py --workflow
```

核对一次梯度与参数更新；固定数据划分、初始化和更新预算，用验证 MSE 从候选学习率中选择模型，再报告所选模型的测试误差。保存训练／验证曲线、候选比较表和第一步记录，说明三份数据分别参与了哪些操作。默认结果与修改方法见 [2.1](01_gradient_descent.md)。

接着可运行 `python code/ch02_optimization/lms_vs_adam.py`，在相同更新预算下比较优化器。

完成后可进入[信号检测项目](../../projects/signal_detection/README.md)，比较不同虚警率要求下的阈值、检测率与误报。

## 代码实验

| 入口 | 观察内容 |
|---|---|
| [`linear_logistic_regression.py --workflow`](../../code/ch02_optimization/linear_logistic_regression.py) | 第一轮梯度、训练／验证曲线、学习率选择与测试评价 |
| [`lms_vs_adam.py`](../../code/ch02_optimization/lms_vs_adam.py) | 相同步数预算下的更新与测试误差 |
| [`linear_logistic_regression.py`](../../code/ch02_optimization/linear_logistic_regression.py) | 拟合、概率和分类边界 |
| [`decision_tree_random_forest.py`](../../code/ch02_optimization/decision_tree_random_forest.py) | 单树与森林的训练／测试差异 |
| [`data_mining_patterns.py`](../../code/ch02_optimization/data_mining_patterns.py) | 标准化、PCA、聚类与异常检查 |

其余脚本、依赖与输出见[代码运行指南](../appendix/C_code_guide.md)，实验图与分析见对应正文。

## 专题阅读

| 遇到的问题 | 入口 |
|---|---|
| 凸性、最优条件与对偶怎样影响求解 | [凸分析](extensions/convex_analysis.md) |
| 曲率、步长和正则项怎样影响更新与收敛 | [二阶方法、学习率调度与正则化](extensions/advanced_optimization.md) |
| 请求分配怎样写成变量、目标与约束 | [资源分配与排队模型](extensions/operations_research_basics.md) |
| 阈值怎样选择分支，递归怎样返回预测路径 | [树节点与递归预测](extensions/tree_data_structures.md) |
