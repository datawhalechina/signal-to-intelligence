# 选读：用噪声子空间估计多个频率

前置：[1.8 的协方差与子空间](../08_matrix_decomposition.md)。本页采用归一化频率（cycles/sample），解释怎样从延迟观测中分离方向，再搜索频率；低秩分解的定义查正文。

<a id="music算法-multiple-signal-classification" name="music算法-multiple-signal-classification"></a>

## 复指数个数与实正弦个数怎样决定子空间维数

先考虑 K 个不同的复指数：

$$y[n]=\sum_{k=1}^{K}A_ke^{j2\pi f_kn}+w[n].$$

取长度为 M 的延迟向量作为一列，N 个样本形成 L=N−M+1 列。理想无噪矩阵在频率不同、幅度非零且维度足够时秩为 K。实余弦则包含正负频率两项：对不在 DC 或 Nyquist 的 K 个不同正频率，理想信号子空间维数通常为 2K。[实信号维数说明](https://www.mathworks.com/help/signal/ref/pmusic.html)

因此，原绘图脚本的两个实余弦使用四个信号方向；不能把复指数模型中的 K 原样套入实余弦输入。实现要同时保存物理频率个数、信号维数与搜索范围。

## 从延迟观测的二阶矩得到噪声方向

令第 n 列为 $\mathbf x_n=[y[n],\ldots,y[n+M-1]]^{\mathsf T}$，构造

$$
\mathbf X=[\mathbf x_0,\ldots,\mathbf x_{L-1}],
\qquad
\widehat{\mathbf R}=\frac1L\mathbf X\mathbf X^{\mathsf H}.
$$

这里直接计算未去样本均值的二阶矩，不能默认为“任意数据已中心化的协方差”。重叠列共享采样点，L 也不是独立观测次数；噪声假设、频率间隔与有限样本都会影响分解。

在白噪声与模型匹配的条件下，用大特征值对应的方向组成信号子空间，其余方向组成 $\mathbf Q_w$。信号维数必须小于 M，并有足够列数支持该秩；未知阶数和有色噪声需要另外估计或处理。

## 用导向向量与噪声子空间的正交关系搜索频率

$$
\mathbf a(f)=[1,e^{j2\pi f},\ldots,e^{j2\pi f(M-1)}]^{\mathsf T}.
$$

$$P_{\mathrm{MUSIC}}(f)=\frac1{\|\mathbf Q_w^{\mathsf H}\mathbf a(f)\|_2^2}.$$

在扫描网格上寻找局部峰，并按预设的最小峰距筛选 K 个候选，不是把最高的 K 个相邻网格点直接当作 K 个频率。伪谱不是校准后的信号功率；网格更密也不等于新增观测或保证分辨近邻频率。

## 实验：同一组频率，分别使用复信号与实信号

从仓库根目录运行下面的示例，复用脚本中的估计函数；导入不运行绘图。

```python
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("music_demo", "code/ch01_dsp/music_algorithm.py")
demo = module_from_spec(spec)
spec.loader.exec_module(demo)
rng = np.random.default_rng(42)
time = np.arange(256)
truth = np.array([0.100, 0.145])
clean = np.exp(2j*np.pi*truth[0]*time) + 0.75*np.exp(2j*np.pi*truth[1]*time + .35j)
noise = 0.05*(rng.normal(size=256) + 1j*rng.normal(size=256))
observation = clean + noise
complex_result = demo.music_frequency_estimate(observation, 2, window_size=64, model="complex")
real_result = demo.music_frequency_estimate(observation.real, 2, window_size=64, model="real")
for name, record in (("complex", complex_result), ("real", real_result)):
    print(name, "信号维数", record["signal_dimension"],
          "估计频率", record["estimated_frequencies"])
    assert np.allclose(record["estimated_frequencies"], truth, atol=0.001)
```

默认应得到接近 0.100、0.145 的频率，复信号／实信号的子空间维数分别为 2／4。本例只验证固定数据、阶数与噪声下的估计；两条输入的噪声结构也不同，不用于排名方法性能。

**只改模型阶数，观察谱峰怎样变。** 保持观测和扫描网格不变，把阶数改为 1，比较峰数和估计偏差。想看扫描精度的影响，再把阶数恢复原值，只改扫描间隔。

## 从子空间到频率估计

先从实余弦对照图左侧看怎样按设定的维数划分子空间，再到右侧读取 MUSIC 伪谱的峰。要重现这组图，在仓库根目录运行：

```bash
python code/ch01_dsp/music_algorithm.py
```

![两个实余弦的子空间维数与 MUSIC 峰值](../../../assets/ch01_matrix_decomposition_performance.png)

*图：原实余弦实验采用 N=256、M=80、K=2、信号维数4及 SNR=12 dB；左图按设定维数分组，右图扫描导向向量。它不是本页复信号算例的结果，也不证明普遍的精度优势。*

<a id="esprit算法-estimation-of-signal-parameters-via-rotational-invariance-techniques" name="esprit算法-estimation-of-signal-parameters-via-rotational-invariance-techniques"></a>

## ESPRIT 需要怎样的移位结构

相邻选择矩阵从同一信号子空间提取错开一个采样点的两组行，由其旋转关系估计频率，减少网格峰值搜索。能使用这一关系的前提是数据满足相应的移位结构，且信号阶数与子空间估计可靠。本教程当前实现的是 MUSIC；ESPRIT 留作机制对照，不列为已运行实验。

迁移到表示学习时，可以借鉴“先明确观测模型，再检查保留的方向与任务”的步骤；嵌入空间没有天然的正弦导向向量或白噪声子空间，不能直接用 MUSIC 峰值解释语义。

理论精度的条件见[估计下界](estimation_bounds.md)。返回 [1.8](../08_matrix_decomposition.md)。
