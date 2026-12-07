# 2.5 线性回归与逻辑回归

**核心问题：** 连续值预测和二分类如何写成可优化的问题？

给定同一组传感器特征，可以预测一个连续读数，也可以估计设备处于故障状态的概率。前者要比较预测值离实测值有多远；后者要让正确类别获得较高概率。输出含义变了，损失和评价方法也要跟着变。

---

<a id="线性回归" name="线性回归"></a>

## 用线性回归预测连续值

[2.1 的训练流程](01_gradient_descent.md)已用同一线性模型展示参数更新、验证选型与测试评价。这里先把预测和损失写成矩阵形式，再看怎样把同样的线性分数用于二分类。

给定输入 $X$ 和连续目标 $y$，线性回归使用

$$
\hat{y}=Xw+b
$$

进行预测。常用均方误差为：

$$
L(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

其梯度为：

$$
\frac{\partial L}{\partial w}=\frac{2}{n}X^T(Xw+b-y),\qquad
\frac{\partial L}{\partial b}=\frac{2}{n}\sum_{i=1}^{n}(Xw+b-y)_i
$$

参数可用闭式解或梯度方法估计。线性回归只能直接表示输入特征的线性组合；加入多项式等变换后，模型对变换后的特征仍是线性的。

<a id="逻辑回归" name="逻辑回归"></a>

## 用逻辑回归估计正类概率

二分类时，标签只取 0 或 1。逻辑回归先计算线性分数，再用 Sigmoid 得到模型对正类条件概率的估计，记第 $i$ 个样本的估计为 $\hat{y}_i$：

$$
P(y=1\mid X)=\sigma(Xw+b),\qquad \sigma(z)=\frac{1}{1+e^{-z}}
$$

常用二元交叉熵为：

$$
L(w,b)=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log \hat{y}_i+(1-y_i)\log(1-\hat{y}_i)]
$$

其梯度为：

$$
\frac{\partial L}{\partial w}=\frac{1}{n}X^T(\hat{y}-y),\qquad
\frac{\partial L}{\partial b}=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

直接对接近 0 或 1 的概率取对数容易产生数值问题。脚本从分数 $z_i=(Xw+b)_i$ 计算同一个交叉熵：

$$
L=\frac{1}{n}\sum_i\operatorname{softplus}((1-2y_i)z_i),\qquad
\operatorname{softplus}(u)=\log(1+e^u).
$$

代码用 [`np.logaddexp(0, u)`](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html) 实现稳定计算。若真值为 1、分数为 −1000，损失应约为 1000；给概率加一个小常数再取对数，会掩盖这种高置信错误。

逻辑回归输出位于 0 到 1 的概率估计，但实际校准程度需要用独立数据检查；其决策边界在原始特征空间中仍是线性的。

[5.6 的概率评分算例](../05_llm_basics/06_evaluation.md#probability-calibration)会固定预测标签，只改变分数尺度，检查准确率不变时 Brier 与负对数似然怎样变化。

<span id="两者的区别"></span>

| 方面 | 线性回归 | 逻辑回归 |
|---|---|---|
| 任务 | 连续值预测 | 二分类 |
| 输出 | 任意实数 | 0 到 1 的概率 |
| 常用损失 | 均方误差 | 二元交叉熵 |
| 决策边界 | 不适用 | 线性超平面 |

## 实验：观察回归拟合、分类边界与损失曲线

先在连续值面板对照预测线与实测点，再到分类面板查看 0.5 概率对应的边界。两种损失的数值各自在同一任务内比较。

![Linear and Logistic Regression](../../assets/ch02_linear_logistic_regression.png)

*图2.5：连续值拟合与二分类的训练损失。分类面板中蓝色对应类别 0、红色对应类别 1，黑线是正类概率为 0.5 的分界。*

**代码文件：** [`code/ch02_optimization/linear_logistic_regression.py`](../../code/ch02_optimization/linear_logistic_regression.py)  
**运行方式：** `python code/ch02_optimization/linear_logistic_regression.py`

逻辑回归接口接收 `(n, d)` 特征和 `(n,)` 或 `(n, 1)` 的 0／1 标签，统一为浮点列向量后计算损失与准确率。训练曲线记录每次更新前的损失；终端的“更新后损失”使用返回的参数重新计算，与输出的训练准确率对应同一个模型。

### 固定数据，比较 20 次与 200 次逻辑回归更新

在仓库根目录运行以下代码；复用脚本的数据、梯度与初始化，只改变更新次数：

```python
import importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location(
    "regression_demo", "code/ch02_optimization/linear_logistic_regression.py"
)
regression_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regression_demo)
x, y = regression_demo.generate_logistic_regression_data(seed=42)
logistic_rows = []
for updates in (20, 200):
    w, b, _ = regression_demo.train_logistic_regression(
        x, y, epochs=updates, seed=42
    )
    final_loss, _, _ = regression_demo.logistic_loss_and_gradients(x, y, w, b)
    accuracy = regression_demo.classification_accuracy(x, y, w, b)
    logistic_rows.append({"updates": updates, "train_loss": final_loss,
                          "train_accuracy": float(accuracy)})
print(logistic_rows)
```

完成标准：保存两行更新次数、更新后训练交叉熵和训练准确率，解释损失与准确率是否同时变化。这里检查优化过程；独立数据上的模型选择与测试评价沿用 [2.1 的训练流程](01_gradient_descent.md)，不根据这两行训练分数判断泛化质量。

<span id="与神经网络和语言模型的连接"></span>
<span id="本节小结"></span>

[5.1](../05_llm_basics/01_pretraining.md#prefix-hidden-to-vocabulary)把「线性分数 → 概率 → 交叉熵」扩展到词表上的多分类预测，输入换成语言模型的隐藏向量。

---

<a id="map-regularization" name="map-regularization"></a>

## 选读：高斯先验怎样得到 L2 正则项

完成上面的回归对照后，如果想知道参数惩罚怎样从概率假设得到，再看这一段。[1.7 的 MAP](../01_dsp/07_signal_estimation.md#贝叶斯估计)最大化后验；取负对数后，可以得到“数据拟合项 + 参数约束项”。例如，观测模型为 $\mathbf y=X\mathbf w+\boldsymbol\epsilon$，各观测噪声独立且服从 $\mathcal N(0,\sigma^2)$，参数先验为 $\mathbf w\sim\mathcal N(\boldsymbol\mu,\tau^2I)$，其中 $\sigma^2,\tau^2>0$ 已知。忽略与 $\mathbf w$ 无关的常数，负对数后验为

$$
J(\mathbf w)=\frac{\lVert\mathbf y-X\mathbf w\rVert_2^2}{2\sigma^2}
+\frac{\lVert\mathbf w-\boldsymbol\mu\rVert_2^2}{2\tau^2}.
$$

乘以正常数 $2\sigma^2$ 不改变最优点，得到平方误差和加 $\lambda\lVert\mathbf w-\boldsymbol\mu\rVert_2^2$，其中 $\lambda=\sigma^2/\tau^2$。若拟合项改为本节的平均 MSE，正则系数也要除以样本数 $n$。先验均值为零时，就是常见的 L2 参数惩罚。

```python
import numpy as np

map_inputs = np.array([[1., 0.], [0., 1.], [1., 1.]])
targets = np.array([1., 2., 2.5])
prior_mean = np.array([0.2, -0.2])
noise_variance, prior_variance = 0.25, 1.0
penalty_sum = noise_variance / prior_variance
penalty_mean = penalty_sum / len(targets)
map_weights = np.linalg.solve(
    map_inputs.T @ map_inputs + penalty_sum * np.eye(2),
    map_inputs.T @ targets + penalty_sum * prior_mean,
)
posterior_precision = map_inputs.T @ map_inputs / noise_variance + np.eye(2) / prior_variance
posterior_mean = np.linalg.solve(
    posterior_precision,
    map_inputs.T @ targets / noise_variance + prior_mean / prior_variance,
)
print("MAP / posterior mean:", map_weights, posterior_mean)
print("sum / mean loss penalty:", penalty_sum, penalty_mean)
```

核对两种计算得到同一个参数向量；在这个线性高斯模型中，后验为高斯分布，均值与众数相同。这里给全部参数分量加先验，不另设免惩罚的截距。改变先验均值或方差时，应固定观测，检查参数与预测怎样变化；这个算例说明目标函数的对应关系，不保证新先验提高测试质量。

神经网络也可使用参数正则项，但具体先验解释要回到所用概率模型。L2 与优化器权重衰减的关系见[正则化选读](extensions/advanced_optimization.md#e2-5-正则化与优化不是一回事)，Prompt 中的背景信息则是模型输入，不是此处的参数先验。

方差、样本数与正则系数的速查见[附录 A.5](../appendix/A_math_reference.md#map-l2-reference)。

**下一节：** [2.6 支持向量机与核方法](06_svm_kernel_methods.md)
