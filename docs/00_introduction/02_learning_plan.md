# 学习路径与练习

<span id="学习路径"></span>
<span id="学习计划-task-0–6"></span>

想循序动手，直接从 [Task 0](#task-0) 开始；已有基础，可按下表选章。想看全书顺序，打开[章节路线图](../public/diagrams/tutorial-roadmap.svg)（[手机版](../public/diagrams/tutorial-roadmap-mobile.svg)）。

<span id="快速通道"></span>
<span id="完整路径"></span>

## 按目标选择

| 当前情况 | 建议入口 | 原因 |
|---|---|---|
| 有信号、通信或控制背景，想系统学 | [第 1 章](../01_dsp/README.md) | 从熟悉的变换、滤波和估计出发 |
| 会编程，想补机器学习 | [第 2 章](../02_optimization/README.md) | 先理解损失函数、训练和基本模型 |
| 熟悉深度学习，想理解 LLM | [第 4 章](../04_transformer/README.md) | 先学注意力和位置，再接第 5 章的生成 |
| 准备做多模态项目 | [第 3 章](../03_deep_learning_fast/README.md) → [第 4 章](../04_transformer/README.md) → [5.1](../05_llm_basics/01_pretraining.md) → [第 7 章](../07_multimodal_llm/README.md) | 看视觉编码器、注意力和生成怎样接在一起 |
| 准备部署 LLM 应用 | [第 6 章](../06_llm_applications/README.md)后读[第 8 章](../08_llm_engineering/README.md) | 先明确任务和应用方案，再测量成本与可靠性 |

<span id="每章怎么学"></span>

## Task 0–6

从频谱练到词元生成，最后用音频匹配把时频分析接到多模态。任务编号是练习顺序，按自己的节奏完成。

<span id="task-0"></span>

### Task 0｜准备本地环境

按[本地运行说明](../../README.md#本地运行)安装依赖，在已激活的虚拟环境里运行：

```bash
python -c "import numpy, scipy, matplotlib; print('核心依赖已就绪')"
```

看到「核心依赖已就绪」就可以开始。后面的练习只用 CPU，无需下载模型或数据。

### Task 1｜第 1 章：改一个音调，看哪条谱峰移动

做[双频实验](../01_dsp/README.md#最低实践任务)：把 10 Hz 改成 15 Hz，保持另一个音调和采样条件不变。对照两张频谱图：5 Hz 的峰留在原处，另一条从 10 Hz 移到 15 Hz。

### Task 2｜第 2 章：用验证误差选学习率

做[学习率对照](../02_optimization/README.md#最低实践任务)。在表格里找标为 `selected` 的学习率，核对它的验证误差是不是最低；再到最后一行看这个模型的测试误差。前者用来选学习率，后者评价选好的模型。

### Task 3｜第 3 章：同一张图，训练前后的卷积响应有什么不同

做 [3.2 的卷积表示对照](../03_deep_learning_fast/02_cnn_essence.md#固定同一输入-比较训练前后的表示与预测)。保持条纹图不变，对照训练前后的特征图，找出哪些位置的响应随卷积核的更新而改变。

### Task 4｜第 4 章：改动未来位置，前面的位置会受影响吗

做 [4.1 的三位置注意力练习](../04_transformer/01_attention.md#three-position-aggregation)。保留因果掩码，只改位置 2 的输入，检查位置 1 的输出是否保持不变。再恢复原输入，只去掉掩码，检查位置 1 给位置 2 的权重是否从零变为非零。

### Task 5｜第 5 章：复算一个词元的损失，跟踪下一步生成

按 [5.1 的实验命令](../05_llm_basics/01_pretraining.md#tiny-attention-lm)运行教学模型 `TinyAttentionLM`。在 `trace.json` 中用更新前的记录复算一项损失，再检查生成时选中的第一个词元是否出现在第二步的输入里。

### Task 6｜接到第 7 章：找出一条把后半段声音配到前半段的错例

做 [7.2 的音频匹配练习](../07_multimodal_llm/02_signal_language_alignment.md#最低实践任务)，在报告中找 `tone-low-late`：低音响在后半段，用整段幅度谱匹配时却选了「前半段」。用 [1.4 的短时傅里叶变换（STFT）](../01_dsp/04_time_freq.md#对局部时间窗口分别计算频谱)解释：对照不同时间段的频谱，就能看出低音在哪一段响起。

做完后，可继续[做文本应用](../06_llm_applications/README.md)或[做多模态实验](../07_multimodal_llm/README.md)。
