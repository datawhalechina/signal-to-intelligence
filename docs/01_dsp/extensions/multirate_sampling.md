# 专题：重采样怎样保留频率结构

**从哪里进入：** 读完 [1.2 采样与频谱](../02_fourier.md)和 [1.3 滤波器](../03_filters.md)，需要统一音频、振动或传感器数据采样率时阅读。

本专题回答：改变采样率时，哪些频率能保留，哪些会混叠？这直接影响第 7 章输入编码与第 8 章资源压缩。

## 降采样先限制带宽，再抽取样本

将采样率 $f_s$ 降为 $f_s/M$ 时，先低通，再每 $M$ 个样本取一个：

$$v[n]=(h*x)[n],\qquad y[k]=v[kM].$$

滤波器需要抑制新 Nyquist 频率 $f_s/(2M)$ 附近及以上的成分，并为过渡带预留空间。例如从 8 kHz 降至 4 kHz，原来的 3 kHz 成分若未抑制，会混叠到 1 kHz。若任务依赖 3 kHz 的事件特征，应提高目标采样率或先提取该特征。

图像也有空间采样：[7.4 的棋盘格算例](../../07_multimodal_llm/03_high_resolution.md#sampling-and-patches)比较像素抽取、均值缩小和 patch 展平，区分混叠、细节删除与数据重排。

## 插零升采样后用插值滤波器抑制频谱镜像

升采样 $L$ 倍时，在相邻样本间插入 $L-1$ 个零，再通过低通插值滤波器：

$$u[n]=\begin{cases}x[n/L],&n\text{ 为 }L\text{ 的整数倍},\\0,&\text{其他}.\end{cases}$$

再计算 $y[n]=(h*u)[n]$。

插零产生频谱镜像；插值滤波器抑制镜像，并按约定设置增益以保持幅度。升采样提供更密的采样网格，原观测可恢复的信息仍受原采样带宽限制。

## 用有理比统一音频采样率

44.1 kHz 转为 48 kHz 的采样率比为 $160/147$。实际可以使用多相滤波实现插值与抽取，避免显式生成大量零样本。

### 实验：保留 500 Hz，抑制混叠到 1 kHz 的成分

以下示例在内存中构造信号，使用 [SciPy 多相重采样](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)。默认边界按零延拓处理；为区分通带与边缘影响，幅度测量跳过两端各 100 个输出样本。它不是流式滤波器的延迟验收。

```python
import numpy as np
from scipy.signal import resample_poly

fs = 8000
t = np.arange(fs) / fs
x = np.sin(2 * np.pi * 500 * t) + np.sin(2 * np.pi * 3000 * t)
raw = x[::2]
filtered = resample_poly(x, up=1, down=2)
target_fs = fs // 2

def tone_amplitude(samples, frequency, rate, trim=100):
    indices = np.arange(trim, len(samples) - trim)
    phase = 2 * np.pi * frequency * indices / rate
    basis = np.column_stack([np.sin(phase), np.cos(phase)])
    coefficients = np.linalg.lstsq(basis, samples[indices], rcond=None)[0]
    return float(np.linalg.norm(coefficients))

amplitudes = {
    name: {frequency: tone_amplitude(samples, frequency, target_fs)
           for frequency in (500, 1000)}
    for name, samples in (("raw", raw), ("filtered", filtered))
}
print("样本数", len(x), len(raw), len(filtered))
print("按各自采样率计算的时长", len(x) / fs, len(filtered) / target_fs)
print("内部区间的正弦幅度", amplitudes)
assert len(raw) == len(filtered) == 4000
assert amplitudes["raw"][1000] > 0.99
assert amplitudes["filtered"][1000] < 0.01
assert abs(amplitudes["filtered"][500] - 1) < 0.01
```

预期两条降采样路径都得到 4000 个样本、时长仍为 1 秒。直接抽取保留幅度约为 1 的 1 kHz 混叠分量；滤波路径保留 500 Hz，并抑制上述混叠。这里检查两个已知频率，不代表整个阻带都达到相同衰减。

最低实践：对两条输出计算 4 kHz 频率坐标下的频谱，再分别检查首尾与内部区间。将 `padtype` 改为 `line`，保持信号不变，比较边缘样本与内部幅度；另外记录 SciPy 版本、边界方式和目标采样率。不要仅把文件中的采样率字段改为 4 kHz，那会改变播放时长与频率解释，而没有执行重采样。

## 从重采样结果进入多模态实验

更改模型输入采样率时，先检查模型要求的采样率与预处理，再用同一事件的数据比较识别与检索结果。频率坐标、窗口长度和时间戳应随采样率一起换算。

例如，起点相同的录音中，0.25 秒对应原 8 kHz 的索引 2000、目标 4 kHz 的索引 1000。统一采样率只是统一时间间隔，不能消除设备起点偏移、时钟漂移或采集延迟；同步仍需时间戳或对应事件。迁移到多模态时，分别检查采样网格、事件对应与任务信息保留。

**返回：** [第 1 章](../README.md) · **继续：** [信号—语言对齐](../../07_multimodal_llm/02_signal_language_alignment.md)
