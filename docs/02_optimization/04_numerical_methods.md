# 2.4 数值方法与训练检查

**核心问题：** 数学公式正确时，计算为什么仍可能失败？

核对斜率的梯度时，可以把斜率往两边各挪一点，再从两次损失之差估算变化率。如果挪得太小，两次损失可能被计算机舍入成同一个数，算出零梯度。先比较三档差分步长，找出梯度从哪一档开始失真；再看梯度相同时，学习率怎样改变更新幅度。

---

<a id="数值梯度检查" name="数值梯度检查"></a>

## 实验：先核对梯度，再检查参数更新

用同一个线性回归任务练习两种检查：在固定参数上，用中心差分核对梯度；再从相同初始参数出发，检查不同学习率怎样改变首步更新。

中心差分近似为：

$$
\frac{\partial L}{\partial\theta_i}\approx
\frac{L(\theta_i+h)-L(\theta_i-h)}{2h}
$$

它可用于检查反向传播实现，但不适合训练：每个参数都要重复前向计算，而且 $h$ 太大会有截断误差，太小会有舍入误差。

比较解析梯度 $g$ 与数值梯度 $\hat g$ 时，可使用相对误差：

$$
\frac{\lVert g-\hat g\rVert}
{\max(1,\lVert g\rVert,\lVert\hat g\rVert)}
$$

梯度检查应关闭 dropout 等随机操作，并使用较高精度和小规模输入。

### 固定三个样本，核对斜率和截距的梯度

沿用 2.1 的线性回归损失，固定三个样本和同一组参数。解析梯度取自训练脚本；数值梯度只根据预测误差计算，每次只扰动斜率或截距中的一个。从仓库根目录运行：

```python
import numpy as np
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch02_optimization/linear_logistic_regression.py")
x = np.array([[-1.0], [0.0], [2.0]], dtype=np.float64)
y = np.array([[0.0], [1.0], [4.0]], dtype=np.float64)
theta = np.array([0.5, -0.25])
_, dw, db = demo.linear_mse_and_gradients(x, y, theta[:1, None], theta[1])
analytic = np.array([dw.item(), db])


def mse(params):
    prediction = x * params[0] + params[1]
    return np.mean((prediction - y) ** 2)


gradient_checks = []
for h in (1e-2, 1e-5, 1e-16):
    directions = h * np.eye(theta.size)
    numeric = np.array([
        (mse(theta + delta) - mse(theta - delta)) / (2 * h)
        for delta in directions
    ])
    finite = bool(np.isfinite(analytic).all() and np.isfinite(numeric).all())
    error = np.linalg.norm(analytic - numeric) / max(
        1.0, np.linalg.norm(analytic), np.linalg.norm(numeric)
    ) if finite else float("nan")
    gradient_checks.append((h, numeric, finite, error))
    print(f"h={h:g}, ||g||={np.linalg.norm(analytic):.6f}, "
          f"analytic={analytic}, numeric={numeric}, finite={finite}, error={error:.3g}")
```

保存三档输出，先看最后一行：`h=1e-16` 时，即使 `finite=True`，也要看 `error`。前两档的数值梯度应接近解析结果 `[-3.833333, -3.500000]`，归一化误差小于 `1e-8`。步长太小时，两个损失值接近到浮点数难以区分，相减后再除以小步长，就可能得到一个有限但偏差很大的梯度。

这里故意选二次损失：用精确算术做中心差分，可以得到精确梯度。因此这个例子能单独展示舍入误差。换成一般损失，还要考虑用有限步长近似导数产生的截断误差。

<a id="关联实验" name="关联实验"></a>

### 固定数据，比较两种学习率的首步更新

```bash
python code/ch02_optimization/linear_logistic_regression.py --workflow \
  --learning-rates 0.01 0.05 \
  --report-path data/generated/ch02_gradient_step_check/metrics.json \
  --figure-path data/generated/ch02_gradient_step_check/ch02_training_workflow.png
```

先预测结果：两组从同一个初值出发、用同一批训练样本，所以首步梯度相同；学习率从 0.01 改为 0.05，参数改变量变为原来的 5 倍。

再打开 `data/generated/ch02_gradient_step_check/metrics.json`，比较两个候选的 `first_step`：先核对 `dw`、`db`，再用更新后的参数减去更新前的参数。这里用 2.1 的训练集；上面的中心差分用三个固定样本。比较首步梯度时，只在这两组学习率之间比较。

---

**首读到这里：** 能解释极小步长为什么失真、学习率改变的是更新幅度而不是首步梯度，就可以继续。遇到溢出、解敏感或深层网络梯度异常时，再查下面对应的段落。

<a id="区分浮点误差与问题本身的敏感性" name="区分浮点误差与问题本身的敏感性"></a>

## 按现象查原因：上溢与问题敏感性

若同一梯度只在极小的差分步长下失真，先查浮点精度。换用合理精度后，若问题对输入的微小变化仍很敏感，再查条件数；若直接出现非有限值，可以先查指数和对数运算。

<a id="浮点数不是实数" name="浮点数不是实数"></a>

### 减去最大值，避免 Softmax 指数上溢

计算机用有限位表示数值，因此会出现舍入、上溢和下溢。两个常见例子是：

- 很大的数与很小的数相加，小数可能被舍弃；
- 直接计算 $\exp(x)$ 或 $\log p$，可能产生 `inf` 或 `-inf`。

Softmax 应使用减去最大值的稳定形式：

$
\operatorname{softmax}(x_i)=
\frac{\exp(x_i-\max_jx_j)}{\sum_k\exp(x_k-\max_jx_j)}
$

这不会改变结果，因为分子和分母乘了相同常数，但能降低指数上溢风险。

<a id="条件数" name="条件数"></a>

### 条件数：输入的小变化会把解改变多少

条件数描述输入小变化可能被问题本身放大的程度。对可逆矩阵 $A$：

$
\kappa(A)=\lVert A\rVert\lVert A^{-1}\rVert
$

条件数大时，即使算法实现正确，测量噪声或舍入误差也可能导致解明显变化。特征缩放、正则化和重新参数化可改善部分问题，但不能消除数据本身的不可辨识性。

## 训练出现异常时，先定位第一个异常步骤

<a id="深层网络中的数值问题" name="深层网络中的数值问题"></a>

### 梯度沿网络逐层传递时怎样放大或缩小

链式法则会连续相乘 Jacobian。其尺度长期小于或大于 1 时，可能出现梯度消失或爆炸。常见控制手段包括：

- 合理初始化和输入标准化；
- 残差连接与归一化；
- 梯度范数监控和裁剪；
- 稳定的损失实现；
- 混合精度下的损失缩放或更合适的数据类型。

不同硬件对 FP16、BF16 和 FP32 的支持不同。混合精度的速度、显存和误差收益需要实际测量，不能固定写成某个倍数。

<a id="排查顺序" name="排查顺序"></a>

### 从损失、梯度和复现结果定位异常

| 现象 | 首先检查 |
|---|---|
| 损失为 NaN/Inf | 首个非有限张量、学习率、除零、指数与对数 |
| 损失不下降 | 数据与标签、梯度是否存在、参数是否更新 |
| 梯度很大 | 损失尺度、异常样本、归一化与梯度范数 |
| 结果不可复现 | 随机种子、数据顺序、非确定算子和依赖版本 |

应定位“第一个出现异常的步骤”，而不是在训练结束后只看最终损失。

<span id="本节小结"></span>

**继续读：** 想把连续值预测扩展到概率分类，进入 [2.5 线性回归与逻辑回归](05_linear_logistic_regression.md)；想看特征本身怎样随参数更新，进入 [3.1 为什么需要深度学习](../03_deep_learning_fast/01_why_deep_learning.md)。
