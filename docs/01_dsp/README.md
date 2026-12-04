# 第 1 章：传统数字信号处理

从含噪观测出发，学习怎样分析频率、滤除干扰、检测事件和估计参数。后续章节会把固定变换与可学习卷积、注意力相比较，关注参与计算的位置、权重来源和输出变化。

![从 DSP 到 Transformer 的信息处理桥接](/diagrams/ch01-03-information-processing-bridge.svg)

*章节主图：对照固定信号变换、可学习卷积和注意力，比较参数来源、聚合位置和输出表示。*

## 小节目录

按“表示 → 频域 → 滤波 → 时频 → 随机建模 → 检测与估计 → 子空间方法”阅读。已掌握的部分可直接进入实验。

进入后续章节时，优先掌握观测模型、误差评价、SVD/PCA 与低秩近似。CRB、QR、MUSIC 和 ESPRIT 按估计精度或数值求解需要选读，不作为第 2 章的统一前置。

| 小节 | 要回答的问题 |
|---|---|
| [1.1 信号的三种视角](01_signals.md) | 时域、频域和时频图分别显示什么？ |
| [1.2 傅里叶变换与频谱分析](02_fourier.md) | 怎样读取幅度、频率和相位，判断采样率是否足够？ |
| [1.3 滤波器与卷积](03_filters.md) | 怎样按局部系数组合输入，保留或抑制频率成分？ |
| [1.4 时频分析](04_time_freq.md) | 怎样定位频率变化发生的时刻？ |
| [1.5 随机信号](05_random_signals.md) | 怎样用均值、相关函数和 PSD 描述含噪观测？ |
| [1.6 信号检测](06_signal_detection.md) | 怎样设定阈值，比较误报与漏报？ |
| [1.7 信号估计](07_signal_estimation.md) | 怎样从观测估计未知参数并评价误差？ |
| [1.8 矩阵分解应用](08_matrix_decomposition.md) | 怎样用 SVD、PCA 和子空间方法压缩或分离结构？ |

编码—解码的信号处理入口见 [1.1](01_signals.md#从信号变换到编码与解码)，可学习组件与任务头见 [3.1](../03_deep_learning_fast/01_why_deep_learning.md#编码器、解码器与任务头)；卷积与 CNN 的对照见 [3.2](../03_deep_learning_fast/02_cnn_essence.md)，正弦位置编码见 [4.3](../04_transformer/03_positional_encoding.md)。

## 最低实践任务

先运行频谱和检测实验：

```bash
python code/ch01_dsp/fft_spectrum.py
python code/ch01_dsp/signal_detection.py
```

构造或修改包含两个频率成分与噪声的输入，改变一次噪声强度，保存修改前后的频谱与检测结果。记录频谱峰值、阈值、误报或漏报的变化，解释噪声怎样影响观察与判决。

完成后可进入[信号检测项目](../../projects/signal_detection/README.md)，在固定虚警率下比较能量检测与匹配滤波，再检查模板失配。

## 代码实验

| 推荐实验 | 入口 | 观察内容 |
|---|---|---|
| 频率分解 | [`fft_spectrum.py`](../../code/ch01_dsp/fft_spectrum.py) | 频谱峰、幅度与相位 |
| 时频定位 | [`time_freq_analysis.py`](../../code/ch01_dsp/time_freq_analysis.py) | 窗长与时间／频率分辨率 |
| 检测判决 | [`signal_detection.py`](../../code/ch01_dsp/signal_detection.py) | 阈值、检测率与虚警率 |
| 参数估计 | [`parameter_estimation.py`](../../code/ch01_dsp/parameter_estimation.py) | 噪声与样本量怎样改变估计误差 |

完整脚本、依赖和图片清单见[代码运行指南](../appendix/C_code_guide.md)。实验图与结果解释位于对应小节。

## 专题阅读

| 遇到的问题 | 阅读入口 | 保存什么结果 |
|---|---|---|
| 峰变宽、弱信号被掩盖，或需要选滤波参数 | [窗函数与滤波器参数](extensions/advanced_topics.md) | 窗长、主瓣与旁瓣、滤波输出变化 |
| 音频或传感器需要统一采样率 | [重采样与抗混叠](extensions/multirate_sampling.md) | 原采样率、目标采样率与混叠峰 |
| 递推怎样保存历史，反馈为何衰减或振荡 | [状态递推、稳定性与反馈](extensions/linear_systems.md) | 时间索引与冲激响应 |
| 怎样结合历史和含噪观测估计状态 | [时间序列与递推估计](extensions/stochastic_processes.md) | ACF、预测残差与状态估计误差 |
| 估计方差距理论界还有多远 | [Fisher 信息与估计下界](extensions/estimation_bounds.md) | 参数、正则条件与参考界 |
| 怎样分辨多个接近的频率 | [MUSIC 与 ESPRIT](extensions/subspace_frequency_estimation.md) | 模型阶数、谱峰与失配条件 |
