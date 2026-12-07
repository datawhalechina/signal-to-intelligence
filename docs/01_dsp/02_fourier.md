# 1.2 傅里叶变换与频谱分析

**核心问题：** 怎样从采样信号中读出频率、幅度和相位，并判断采样率是否足够？

两种音调叠在一起，时域波形通常看不出各自的频率。先从采样得到的频谱找出两个峰，再用较低的采样率采同一段声音。原来的音调没变；如果高频成分在新频谱里读成了低频，变化的是采样点所能区分的频率。

---

<a id="连续变换、离散变换与-fft-计算" name="连续变换、离散变换与-fft-计算"></a>

## 从波形到频率分量

<span id="用正弦分量表示信号"></span>
<span id="幅度、频率和相位怎样组成一个分量"></span>
<span id="分解频率成分怎样帮助检测和滤波"></span>
<span id="复数基础回顾"></span>

以两个音调为例，连续波形 $x(t)$ 是两条正弦波之和，每条都有自己的幅度、频率和初相。以每秒 $f_s$ 个样本记录它，得到 $x[n]=x(n/f_s)$；取出其中 $N$ 个点，离散傅里叶变换（DFT）将它们换成一组频率系数 $X[k]$。复数系数的模与幅角见[附录 A.3](../appendix/A_math_reference.md#a-3-复数基础)。

<span id="离散傅里叶变换-dft"></span>
<span id="快速傅里叶变换-fft"></span>

先想象频谱上有一根竖线标在第 $k$ 格。如果采样率是 $f_s$，一共取了 $N$ 点，那么频率格之间相差 $f_s/N$ Hz；在非负频率半谱上，第 $k$ 格就是 $kf_s/N$ Hz。这一格的复数 $X[k]$ 有两个读法：看模可以比较峰的强弱，看幅角可以读这一频率分量的相位。要把峰高换算成信号幅度，还要按后面的实验约定归一化。

DFT 从 $N$ 个样本算出这些复数系数，逆 DFT 用全部系数恢复原序列：

$$X[k]=\sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N},\qquad
x[n]=\frac{1}{N}\sum_{k=0}^{N-1}X[k]e^{j2\pi kn/N}.$$

直接按定义计算全部系数需要 $O(N^2)$；常用 FFT 算法以 $O(N\log N)$ 计算同一个 DFT。

<span id="连续傅里叶变换-cft"></span>

<details>
<summary>选读：连续傅里叶变换的正变换与逆变换</summary>

对满足变换与反演条件的连续信号：

$$X(f)=\int_{-\infty}^{\infty}x(t)e^{-j2\pi ft}\,dt,\qquad
x(t)=\int_{-\infty}^{\infty}X(f)e^{j2\pi ft}\,df.$$

</details>

<a id="频谱分析" name="频谱分析"></a>

## 从频谱读峰值和相位

<span id="幅度谱-magnitude-spectrum"></span>
<span id="相位谱-phase-spectrum"></span>
<span id="功率谱-power-spectrum"></span>

| 读什么 | 怎样从系数得到 | 注意什么 |
|---|---|---|
| 幅度 | $\lvert X[k]\rvert$，复系数的模 | 比较幅值时固定归一化方式 |
| 相位 | $\angle X[k]$，由虚部和实部的 $\operatorname{atan2}$ 得到 | 幅度接近零的频点不适合解释相位 |
| 平方幅度 | $\lvert X[k]\rvert^2$ | 报告功率谱或功率谱密度时，说明归一化、采样率、窗函数与记录长度 |

### 实验：从合成信号读取频谱峰与相位

```bash
python code/ch01_dsp/fft_spectrum.py
```

![FFT 的幅度谱与相位谱](../../assets/ch01_fft_spectrum.png)

*实验图：先在幅度谱定位合成信号的两个峰，再到相位谱读对应频点。频点间隔由采样率与样本数决定。*

固定频率成分，改变噪声强度，观察峰附近的谱线变化。只看幅度无法区分所有波形：连续信号整体延迟会改变相位，但不改变幅度谱。

<a id="move-one-spectral-peak" name="move-one-spectral-peak"></a>

#### 改一个音调，找移动的谱峰

把 5 Hz 和 10 Hz 两个正弦波相加，然后只把 10 Hz 改成 15 Hz。从仓库根目录运行：

```bash
python - <<'PY'
from runpy import run_path

fft = run_path("code/ch01_dsp/fft_spectrum.py")
for frequencies in ([5, 10], [5, 15]):
    result = fft["run_experiment"](signal_freq=frequencies, seed=42)
    peaks = sorted(result["detected_freqs"])
    print("谱峰（Hz）：", ", ".join(f"{peak:g}" for peak in peaks))
PY
```

两次分别读到 **5、10 Hz** 和 **5、15 Hz**。5 Hz 的成分没变，对应的峰也留在原位。

<span id="叠加、时移、频移和卷积怎样改变频谱"></span>
<span id="_1-线性性"></span>
<span id="_2-时移性"></span>
<span id="_3-频移性"></span>
<span id="_4-卷积定理"></span>

<details>
<summary>回查：叠加、时移、频移和卷积对频谱的影响</summary>

记 $X(f)=\mathcal{F}(x)$。在相应变换存在时：

| 时域操作 | 频域结果 |
|---|---|
| 线性组合 | $\mathcal{F}(ax+by)=a\mathcal{F}(x)+b\mathcal{F}(y)$ |
| 延迟 $t_0$ | $\mathcal{F}(x(t-t_0))=e^{-j2\pi f t_0}X(f)$，只改变相位 |
| 乘上复指数 | $\mathcal{F}(x(t)e^{j2\pi f_0t})=X(f-f_0)$，平移频谱 |
| 卷积 | $\mathcal{F}(x*h)=\mathcal{F}(x)\cdot\mathcal{F}(h)$，下一节用于解释滤波 |

</details>

<a id="采样定理-nyquist定理" name="采样定理-nyquist定理"></a>

## 采样率不足时会看到什么

<span id="连续信号怎样通过均匀采样表示"></span>
<span id="带限信号的采样率条件"></span>
<span id="采样率不足时-高频成分发生混叠"></span>
<span id="_10-khz-信号在两种采样率下的结果"></span>

对最高频率为 $f_{\max}$ 的理想带限连续信号，若采用均匀采样并允许理想重建，一个常用充分条件是

$$f_s>2f_{\max}.$$

$f_s/2$ 称为 Nyquist 频率。恰好位于边界的正弦分量可能因相位导致样本退化，实际系统还需要抗混叠滤波器和过渡带，因此通常保留裕量。

比较同一个 10 kHz 纯音：高于 20 kHz 采样时，在理想条件下可恢复；以 15 kHz 采样时，10 kHz 分量在实信号的单边幅度谱上表现为 5 kHz，单凭这些样本无法区分原来是哪一个频率。

<a id="用频谱分析音频、图像和调制信号" name="用频谱分析音频、图像和调制信号"></a>

## 选读：从时间频率到空间频率

<span id="从一维周期延伸到二维空间频率"></span>

对图像，频率沿水平和垂直两个空间方向变化。观察条纹图像的空间频谱时，先找画在中心的直流分量，再看偏离中心的谱峰对应哪个方向、哪种周期。

![一维时间频率和二维空间频率](../../assets/ch01_fourier_2d.png)

*图 1.2b：上行为一维信号与频谱，下行为图像与空间频率谱。中心直流分量对应图像的平均亮度。*

运行 `python code/ch01_dsp/fourier_2d.py`，比较分析轴从时间变成空间后，谱峰对应什么结构。

<span id="与-llm-的联系"></span>
<span id="位置编码-用不同频率表示位置"></span>
<span id="rope-把位置信息写进复数旋转"></span>
<span id="从采样问题借用一个检查项-离散化丢失了什么"></span>
<span id="频率分量、聚合权重和窗口范围怎样区分"></span>

**迁移到 Transformer：** 傅里叶分析计算输入在频率基上的系数；[4.3 的正弦位置编码](../04_transformer/03_positional_encoding.md#正弦位置编码)则把位置索引变成向量。傅里叶系数描述信号在指定频率基上的分量，注意力权重由输入经投影、匹配和归一化得到，用来聚合 Value。分词也涉及表示取舍，但不存在可直接套用的语言版 Nyquist 定理。

<span id="本节小结"></span>

**下一节：** [1.3 滤波器与卷积](03_filters.md)
