# 选读：用 Fisher 信息检查估计精度的下界

同样的噪声和样本数下，提示音幅度估计的方差最小能到多少？在满足相应条件时，可以把 [1.7 的估计误差](../07_signal_estimation.md)与由 Fisher 信息算出的方差下界对照。

## 克拉美罗界（Cramér-Rao Bound, CRB）

<a id="定义" name="定义"></a>

### 无偏估计器的方差，与有偏估计器的 MSE 分别比较

**CRB：** 在模型可辨识并满足相应正则性条件时，给出无偏估计器方差的下界。

$$\text{Var}(\hat{\theta}) \geq \text{CRB}(\theta) = \frac{1}{I(\theta)}$$

其中标量参数时 $I(\theta)$ 是 Fisher 信息；向量参数时应使用 Fisher 信息矩阵，CRB 写成协方差矩阵的不等式。

当信息矩阵正定且相关正则条件成立时，$\operatorname{Cov}(\hat{\boldsymbol\theta})\succeq\mathbf I^{-1}$；这里是半正定矩阵序，不是逐元素比较。标量估计的 MSE 还包含偏差平方，有偏估计器应使用相应的有偏界或风险分析，不能只拿其 MSE 与无偏 CRB 比大小。

### Fisher 信息：标量与向量形式

**标量参数：**
$$I(\theta)=\mathbb E\left[\left(\frac{\partial\log p(\mathbf y;\theta)}{\partial\theta}\right)^2\right]$$

**向量参数：** 若得分向量为 $\nabla_{\boldsymbol\theta}\log p(\mathbf y;\boldsymbol\theta)$，则 Fisher 信息矩阵为

$$
\mathbf I(\boldsymbol\theta)
=\mathbb E\!\left[
\nabla_{\boldsymbol\theta}\log p(\mathbf y;\boldsymbol\theta)
\nabla_{\boldsymbol\theta}\log p(\mathbf y;\boldsymbol\theta)^{\mathsf T}
\right].
$$

**性质：**
- 使用 $1/I(\theta)$ 形式需要信息有限且严格为正；可辨识本身不保证每个参数点都有非零局部灵敏度。
- 信息增大使对应下界降低，但不保证某个有限样本估计器已达到该界。
- 条件于同一固定参数的独立观测，满足得分期望为零等正则条件时信息相加；复制同一条已观测数据不是一次新的独立测量。

### 高斯噪声下的CRB

**对于独立同方差实高斯噪声、已知且不随参数变化的方差，以及标量均值参数，Fisher 信息为：**
$$I(\theta) = \frac{1}{\sigma^2} \sum_{n=0}^{N-1} \left(\frac{\partial s(x[n];\theta)}{\partial \theta}\right)^2$$

**CRB：**
$$\text{CRB}(\theta) = \frac{\sigma^2}{\sum_{n=0}^{N-1} \left(\frac{\partial s(x[n];\theta)}{\partial \theta}\right)^2}$$

若幅度、频率、相位或噪声方差一起未知，应构造联合信息矩阵，并从其逆矩阵读取目标参数的界。把其他未知量当作已知常量，可能得到过于乐观的比较；矩阵奇异时也不能用伪逆数字自动宣称各参数可辨识。

### 实验：固定先验，比较无偏方差与有偏 MSE

从仓库根目录运行，复用 [1.7](../07_signal_estimation.md)的实高斯幅度模型。只估计已知正弦模板的幅度，频率和相位已知；先验固定为均值0、方差0.25，不从每次观测的真值生成先验。

```python
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np

spec = spec_from_file_location("amplitude_demo", "code/ch01_dsp/parameter_estimation.py")
demo = module_from_spec(spec)
spec.loader.exec_module(demo)
result = demo.run_experiment(n_samples=8, noise_variance=1, n_trials=20000,
                             true_amplitude=0.2, prior_mean=0, prior_variance=0.25)
print("无偏 CRB", result["crb"])
print("LS 重复试验方差", result["ls_statistics"]["variance"])
print("后验均值的偏差／方差／MSE", result["bayes_statistics"])
print("固定真值下的后验均值理论 MSE", result["bayes_theory_mse"])
assert np.isclose(result["ls_statistics"]["variance"], result["crb"], rtol=0.05)

template = np.sin(2*np.pi*0.1*np.arange(8) + np.pi/4)
design = np.column_stack([template, template])
joint_information = design.T @ design  # 此处噪声方差为1。
assert np.linalg.matrix_rank(joint_information) == 1
```

此处 LS 的理论方差等于 CRB，经验方差随有限试验变化。收缩估计可以在该固定幅度点得到低于无偏界的 MSE，因为它不是对全部幅度都无偏；换一个固定真值后偏差与风险也会改变。保存独立试验数、偏差、方差和 MSE，再把真值改为2，比较先验错配的代价。

最后的重复列对应两个幅度相加后的同一个模板，观测无法分别区分两者；增加同类样本也不改变设计秩。迁移到模型学习时，先定义参数、似然和观测噪声，再讨论信息或可辨识性，不能将注意力权重或任意损失的 Hessian 直接称为 Fisher 信息。

<a id="接近crb的条件" name="接近crb的条件"></a>

### 怎样判断渐近效率结论是否适用于当前比较

**MLE通常需要在以下条件下才可能逼近CRB：**
1. 模型设定正确，满足常见正则性条件
2. 观测数 $N$ 足够大
3. 参数在内部（不在边界）

还需局部可辨识、非奇异信息及相应可微和矩条件。MLE 在有限样本下可能有偏；是否接近理论界需按同一观测模型与参数范围记录重复试验，而不是由“MUSIC／MLE”等方法名推断。

---


返回 [1.7](../07_signal_estimation.md)。
