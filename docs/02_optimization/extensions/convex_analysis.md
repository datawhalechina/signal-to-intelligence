<a id="扩展-凸分析基础" name="扩展-凸分析基础"></a>

# 选读：凸性、最优条件与对偶

**所属章节：** [第 2 章：优化与机器学习](../README.md)

同一个凸二次目标，步长合适时损失会降，过大时却可能发散。可以先看[步长与条件数对照](#实验-改变初值、步长和条件数-比较优化轨迹)的第四格，再回来区分目标函数的性质与求解算法的条件。

凸性提供的是一组有条件的结构保证：如果问题满足凸性，任何已经存在的局部最优都是全局最优；但凸性本身不保证最优解一定存在、唯一，也不保证任意算法都能找到它。

## 先判断可行域和目标是不是凸的

<a id="凸集" name="凸集"></a>

### 哪些可行域允许在两点之间连线

集合 $C$ 是凸集，当且仅当对任意 $\mathbf x,\mathbf y\in C$ 和 $\lambda\in[0,1]$，都有

$$
\lambda\mathbf x+(1-\lambda)\mathbf y\in C.
$$

几何上，集合内任意两点之间的线段仍在集合内。

常见凸集包括欧氏球、半空间、仿射子空间以及凸集的任意交集。两个凸集的并集不一定是凸集。

<a id="凸函数" name="凸函数"></a>

### 目标怎样与两点的线性插值比较

定义在凸集 $C$ 上的函数 $f$ 是凸函数，当且仅当

$$
f(\lambda\mathbf x+(1-\lambda)\mathbf y)
\leq
\lambda f(\mathbf x)+(1-\lambda)f(\mathbf y).
$$

<span id="一阶与二阶条件"></span>

**用梯度或 Hessian 检查凸性。**

若 $f$ 可微，则凸性等价于

$$
f(\mathbf y)\geq f(\mathbf x)
+\nabla f(\mathbf x)^{\mathsf T}(\mathbf y-\mathbf x),
\qquad \forall\mathbf x,\mathbf y\in C.
$$

若 $f$ 在开凸集上二阶可微，则

$$
\nabla^2f(\mathbf x)\succeq0,
\qquad \forall\mathbf x\in C
$$

是凸性的充要条件。

| 函数 | 性质 | 定义域 |
| --- | --- | --- |
| $x^2$、$e^x$ | 凸 | $\mathbb R$ |
| $-\log x$ | 严格凸 | $x>0$ |
| $\log x$ | 严格凹 | $x>0$ |
| $\|\mathbf x\|_p$，$p\geq1$ | 凸 | $\mathbb R^n$ |

严格凸函数至多有一个全局最优点，但仍需可行域、连续性或强制性等条件保证最优点存在。

## 凸性怎样帮助判断最优，算法何时收敛

<a id="凸优化问题" name="凸优化问题"></a>

### 从目标和约束判断问题是否为凸优化

一个常见标准形式是

$$
\begin{aligned}
\min_{\mathbf x}\quad & f_0(\mathbf x)\\
\text{s.t.}\quad & f_i(\mathbf x)\leq0,\quad i=1,\ldots,m,\\
& \mathbf A\mathbf x=\mathbf b,
\end{aligned}
$$

其中目标 $f_0$ 和不等式约束函数 $f_i$ 均为凸函数，等式约束为仿射约束。

<span id="能保证什么"></span>

**凸问题的最优性保证：**

- 任一局部最优点都是全局最优点。
- 如果最优解存在，最优解集合是凸集。
- 一阶最优性条件在适当可微或次梯度条件下可用于判定全局最优。

<span id="用存在性、唯一性与步长判断求解条件"></span>

**还需分别检查：**

- **存在性：** 例如 $\min_x e^x$ 的下确界是 0，但没有有限 $x$ 取得它。
- **唯一性：** 常数目标或非严格凸目标可能有多个全局最优点。
- **算法收敛：** 梯度下降还需要光滑性、步长和最优解存在等条件。
- **求解成本：** 问题维度、约束结构和条件数仍会影响计算难度。

线性规划、半正定规划、带半正定二次项的二次规划，以及固定特征下的逻辑回归，都是常见凸问题。

<a id="梯度下降的条件化结论" name="梯度下降的条件化结论"></a>

### 光滑性与步长怎样决定梯度下降是否收敛

对无约束、可微且梯度为 $L$-Lipschitz 的凸函数，在最优解存在并使用适当固定步长（例如 $0<\alpha<2/L$）时，梯度下降可以得到目标值收敛结论。若函数还是 $\mu$-强凸的，则可以得到线性收敛率。

这些结论不能缩写成“凸函数上梯度下降必然收敛”：非光滑目标、错误步长、约束处理不当或最优解不存在时，需要其他分析。

<a id="与深度学习的关系" name="与深度学习的关系"></a>

### 为什么固定编码器与联合训练要分开判断

深度网络训练通常关于全部参数是非凸的。原因不是简单地“激活函数非凸”：即使使用某些凸激活，多层参数之间的乘积、缩放对称性和组合结构也会使联合参数化非凸。

例如，仅两层标量线性映射就可得到目标 $f(a,b)=\tfrac12(ab-1)^2$。它对单独的 a 或 b 都是凸二次式，但在 $(0,0)$ 的联合 Hessian 有一正一负两个特征值。因此“每个模块单独易解”和“所有参数一起训练是凸问题”不同；固定编码器后训练线性头，与同时训练编码器也应分别分析。

非凸意味着凸问题的全局保证不再通用，但不能由此推出：

- 一定存在很多差的局部最优；
- 梯度法一定会停在局部最优；
- 过参数化一定更容易优化或一定能够泛化。

实际训练还会遇到鞍点、平坦方向、尺度不适定和随机梯度噪声。优化结果取决于架构、初始化、数据、归一化、优化器和训练预算，应通过独立验证集与多次运行评估。

<span id="逻辑回归与神经网络的对照"></span>

下表对照固定特征和联合学习表示时的问题结构：

| 方面 | 固定特征的逻辑回归 | 多层神经网络 |
| --- | --- | --- |
| 参数化 | 线性 logits | 多层组合 |
| 常用交叉熵目标 | 关于权重凸 | 通常关于全部参数非凸 |
| 局部最优 | 若存在则是全局最优 | 不具备通用保证 |
| 算法结论 | 仍依赖步长、光滑性和数据 | 依赖更多工程与统计条件 |

凸优化并不天然“表达能力有限”，非凸也不天然“效果更好”。凸性描述优化结构，表达能力则由函数族、特征和约束共同决定。

<a id="对偶问题" name="对偶问题"></a>

## 怎样从约束构造目标值的下界

对问题

$$
\min_{\mathbf x} f_0(\mathbf x)
\quad\text{s.t.}\quad f_i(\mathbf x)\leq0,
$$

Lagrangian 为

$$
\mathcal L(\mathbf x,\boldsymbol\lambda)
=f_0(\mathbf x)+\sum_i\lambda_i f_i(\mathbf x),
\qquad \boldsymbol\lambda\geq\mathbf0.
$$

对偶函数

$$
g(\boldsymbol\lambda)=\inf_{\mathbf x}\mathcal L(\mathbf x,\boldsymbol\lambda)
$$

总是给出原最小化问题最优值的下界，这称为弱对偶。对于满足适当约束资格条件（例如 Slater 条件）的凸问题，原问题与对偶问题最优值相等，即强对偶。凸性本身不自动推出强对偶。

## 实验：改变初值、步长和条件数，比较优化轨迹

运行：

```bash
python code/ch02_optimization/convex_analysis_demo.py
```

![不同初值、稳定步长、条件数与对偶下界的构造目标对照](../../../assets/ch02_convex_analysis.png)

*图：前两格比较不同初值；第三格固定二次型特征方向，各组步长取 1/L；第四格在同一个条件数1000的矩阵上单独展示步长越界；第五格保留可为负的非凸目标值；最后一格展示标量约束问题的对偶下界。构造目标不代表模型训练成绩。*

[打开实验原图](../../../assets/ch02_convex_analysis.png)。从仓库根目录运行下列检查，导入脚本不会生成图片：

```python
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np

spec = spec_from_file_location("convex_demo", "code/ch02_optimization/convex_analysis_demo.py")
demo = module_from_spec(spec)
spec.loader.exec_module(demo)
result = demo.run_experiment()
for condition, record in result["conditions"].items():
    assert 0 < record["step"] < 2/record["L"]
    assert np.all(np.diff(record["loss"]) <= 1e-10)
    gradient_norm = np.linalg.norm(record["matrix"] @ record["trajectory"][-1])
    print("条件数／步长／最终目标／梯度范数", condition, record["step"], record["loss"][-1], gradient_norm)
assert result["unstable"][1][-1] > result["unstable"][1][0]

multipliers = np.array([0., 1., 2.])
dual_values = multipliers - .5*multipliers**2
primal_optimum = .5  # min x²/2, subject to x>=1，在 x=1 取得。
assert np.all(dual_values <= primal_optimum)
assert dual_values[1] == primal_optimum
joint_hessian = np.array([[0., -1.], [-1., 0.]])
assert np.linalg.eigvalsh(joint_hessian)[0] < 0
```

对二次目标 $f(x)=\tfrac12x^{\mathsf T}Ax$，这里 A 对称正定、$L=\lambda_{\max}(A)$，最优值为0。各组保留同一特征方向与初始坐标，使用 $1/L$ 步长，最多100次更新，梯度为零时可提前结束；条件数1000的反例另取0.01，超过 $2/L=0.002$，因此发散应归因于越界步长，而不是“凸问题也没有结构保证”。

对偶算例使用 $\tfrac12x^2+\lambda(1-x)$，消去 x 后得到 $g(\lambda)=\lambda-\tfrac12\lambda^2$；$\lambda\ge0$，在1处取得与原问题相同的0.5。严格可行点如 x=2 满足 Slater 条件。

**分别对照步长和条件数。** 保持矩阵不变改变步长，再保持步长规则改变条件数；分别保存目标值、梯度范数与预算，不用目标值变化很小代替梯度或最优性检查。

实验时建议记录：

- 目标函数和可行域是否满足凸性；
- 初始化、步长和停止条件；
- 梯度范数、目标值和是否出现数值异常；
- 改变条件数后收敛速度如何变化。

## 进一步阅读

- [2.1 梯度下降](../01_gradient_descent.md)
- [2.4 数值方法](../04_numerical_methods.md)
- [二阶方法、学习率调度与正则化](advanced_optimization.md)
- [附录 A：数学与符号参考](../../appendix/A_math_reference.md)
- Boyd & Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/)
- Nesterov, *Introductory Lectures on Convex Optimization*

**返回：** [第 2 章：优化与机器学习](../README.md)
