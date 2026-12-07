# 第 1 章：传统数字信号处理

想象用麦克风录下一段环境声，其中夹着一声短促的提示音。直接看波形，可以找到振幅变化；看频谱，可以判断有哪些频率成分；要知道某个频率何时出现，就看时频图。若底噪遮住了提示音，可以先试着滤除干扰，再判断提示音是否出现；确认存在后，还可以估计它的幅度。**检测回答「有没有」，估计回答「是多少」。**

第一次读本章，先看每种方法保留了什么、会漏掉什么。例如，两段声音的整段幅度谱可能接近，却在不同时刻发声。这种对表示取舍的判断，后面还会用到卷积、注意力和音频—文本匹配中。

![从频谱分析和幅度估计，到卷积、递推和注意力](../public/diagrams/ch01-03-information-processing-bridge.svg)

*左侧是本章的信号分析；右侧三格预览第 3、4 章怎样从输入取信息。*

<a id="最低实践任务" name="最低实践任务"></a>

<a id="改一个音调-找移动的谱峰" name="改一个音调-找移动的谱峰"></a>

**动手入口：** [改一个音调，看看哪个谱峰会移动](02_fourier.md#move-one-spectral-peak)。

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

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第1章-dsp基础)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 遇到的问题 | 阅读入口 | 保存什么结果 |
|---|---|---|
| 峰变宽、弱信号被掩盖，或需要选滤波参数 | [窗函数与滤波器参数](extensions/window_and_filter_design.md) | 窗长、主瓣与旁瓣、滤波输出变化 |
| 音频或传感器需要统一采样率 | [重采样与抗混叠](extensions/multirate_sampling.md) | 原采样率、目标采样率与混叠峰 |
| 递推怎样保存历史，反馈为何衰减或振荡 | [状态递推、稳定性与反馈](extensions/linear_systems.md) | 时间索引与冲激响应 |
| 怎样结合历史和含噪观测估计状态 | [时间序列与递推估计](extensions/stochastic_processes.md) | ACF、预测残差与状态估计误差 |
| 估计方差距理论界还有多远 | [Fisher 信息与估计下界](extensions/estimation_bounds.md) | 参数、正则条件与参考界 |
| 怎样分辨多个接近的频率 | [MUSIC 与 ESPRIT](extensions/subspace_frequency_estimation.md) | 模型阶数、谱峰与失配条件 |
