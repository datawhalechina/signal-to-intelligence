# 8.6 多模态输入预算与设备验收

<span id="_8-6-端侧多模态-表示效率的联合验收"></span>

**核心问题：** 录音不变，只把相邻的时频列合在一起，能少存多少数据？还能认对声音种类、频率高低和出现时段吗？

沿用 [7.2 的音频检索](../07_multimodal_llm/02_signal_language_alignment.md)，对同一段录音先算出完整的时频图。频率轴保留 129 行不变；时间轴原有 124 列，把相邻几列分成一组并求平均，每组只留一列。这里的「分箱」就是这些时间组，采样率和录音时长都不变。

在这 12 条合成录音上，把 `129 × 124` 的特征表减成 `129 × 32`，每条只存约四分之一的特征字节，三项都答对的仍是 12 条。再减到 8 列时，11 条答对：一条前半段的高频脉冲被认成同一时段的低频脉冲。

这组结果比较的是**特征数组大小和检索对错**。若要决定能不能部署，还要在目标设备上做同一任务，测处理延迟和峰值内存，再看任务结果和资源开销是否同时达标。

![端侧多模态联合验收](../public/diagrams/ch08-edge-multimodal-acceptance.svg)

*图 8.6-1：沿处理流程查看输入表示、模态编码器、跨模态接口和语言模型四个压缩位置，再对照信号、匹配、输出与设备资源四类指标。*

<a id="最低实践任务" name="最低实践任务"></a>

## 选一项压缩对照

- [音频分箱](#音频实践-减少时间分箱会节省什么)：在本机运行，找一档省下数组空间、但可能把事件认错的配置。
- [图像检索](#clip-input-budget-resources)：回放 CLIP 记录，区分画面细节变少和编码位置变少。
- [视觉生成](#generation-budget-resources)：回放 Qwen 记录，找一处资源变化，再指出一条还需要用图像核实的事实。

记录两档结果，解释一项质量或资源变化。图像和生成路线可直接复算已有记录。

<a id="音频实践-减少时间分箱会节省什么" name="音频实践-减少时间分箱会节省什么"></a>

### 音频：减少时间分箱，比较存储与检索

<span id="音频-减少时间分箱-记录表示存储与匹配错误"></span>

沿用[第 7.2 节的音频基础实验](../../projects/audio_event_detection/README.md#运行项目)中的 8 kHz 音频、固定干净模板与候选文本。查询和模板都把相邻 STFT 帧平均为更少的分箱。运行：

```bash
make run-project-audio-compression
```

本实验比较合成音频的检索质量、特征数组字节数和本机算法耗时。处理流程先计算完整 STFT，再做池化和模板匹配。端侧峰值内存、功耗及语言模型生成成本留到接入目标设备和模型后测量。

默认合成数据上的三属性联合准确率与表示开销如下。每个特征使用 float64，保留 129 个频率点：

| 时间分箱数 | 每条特征数组字节数 | 三属性联合准确率 |
|---|---:|---:|
| 124（原始帧数） | 127968 | 1.000 |
| 32 | 33024 | 1.000 |
| 8 | 8256 | 0.917 |
| 1 | 1032 | 0.667 |

先对照 124 和 32 箱：三项属性都答对的比例相同，每条特征省了 94,944 字节。再看 8 箱，比例降到约 92%；打开错例，判断认错的是事件、频率档位还是时段。

**做到这里就够：** 从 `projects/audio_event_detection/outputs/compression_metrics.json` 选两档，记录三属性联合准确率、双向 Recall@1、每条特征字节数和预热批次计时。想看新错例，比较 124 与 8 分箱的 `errors`；若没有新错例，就记下这个结果。按预先写下的质量下限说明采用哪一档，或回退到哪一档。

<details>
<summary>计时和数组存储量具体包含什么</summary>

计时覆盖 12 条音频的 STFT、池化、归一化与模板搜索，排除模板生成、文本编码、检索排名和文件读写，取五次预热后测量的中位数。该值描述本机上的这段算法。

字节数按匹配特征数组计算。运行期间还会保存完整 STFT、模板和临时数组；输入采样数保持不变。测量整条链路的峰值内存和设备实时性时，需要把这些开销一起计入。

</details>

<a id="clip-input-budget-resources" name="clip-input-budget-resources"></a>

### 图像：比较编码位置、检索与进程内存

<span id="图像-比较实际位置与同网格低细节对照"></span>

运行以下命令读取指标并复算计时摘要，不重新编码图片：

```bash
python -m projects.image_text_retrieval.input_budget
```

[7.4 的真实 CLIP 输入预算](../07_multimodal_llm/04_high_resolution.md#clip-input-budget)已在当前工作站比较50、26、10个编码位置，并保留50位置的低细节对照。600次串行前向分属四个新进程，每组150次，独立图片仍为同一50张。

实际96输入的图→文／文→图 R@1为0.840／0.820，基线为0.980／0.916；视觉前向中位约31.9／60.6ms。测量后RSS则约1295.1／1296.6MiB，其差异不能解释成按位置比例缩小了整个模型内存。输入张量字节、框架分配和进程驻留分别记录，不能用其中一项替代另一项。

**做到这里就够：** 对照原生 224、96 放回 224 和实际 96，记录位置数、双向 Recall@1、前向中位时间和进程 RSS。先指出哪组保持了网格，再说明实际 96 的编码位置和耗时怎样变。需要查某个查询时，从[项目记录](../../projects/image_text_retrieval/INPUT_BUDGET.md)进入逐查询结果。

这里没有语言模型生成，也没有目标设备、功耗或连续流结果；不把当前工作站的视觉前向当作端侧链路验收。

<a id="generation-budget-resources" name="generation-budget-resources"></a>

### 生成：比较视觉预算、输出和 GPU 开销

<span id="生成-复算保存记录-区分速度变化与质量证据"></span>

运行 `python -m projects.image_text_retrieval.generation_budget`，在本机复算已有记录，无需 GPU。实际视觉位置和描述示例见 [7.4](../07_multimodal_llm/04_high_resolution.md#generation-budget-case)。

资源记录来自 RTX 5070 Ti Laptop：每档使用独立进程，沿用同一批 10 张图和解码设置，预热后串行测 3 轮，共 90 次计时。

| 名义预算 | 生成中位（秒） | 新增token中位数，含结束标记 | CUDA已分配峰值（GiB） | CUDA保留峰值（GiB） |
|---|---:|---:|---:|---:|
| 64 | 0.868 | 27.5 | 7.134 | 7.350 |
| 256 | 1.094 | 32 | 7.202 | 7.449 |
| 1024 | 1.543 | 32 | 7.497 | 7.859 |

把预算从 **256 降到 64**，生成中位耗时从 1.094 秒降到 0.868 秒；输出词元中位数也从 32 减到 27.5。这是两档实际输出的耗时差，不能当作等长输出的速度差，也不能单独归因于视觉编码器。

**计时范围：** 从输入已在 GPU 上开始，到 `generate()` 完成并同步为止。包含逐词元生成，不含转成字符串；未单独测首个词元的等待时间（TTFT）。

再读同两档的 CUDA 峰值。已分配量表示 PyTorch 活跃张量的占用，保留量还含缓存块；这两列都只反映框架内存，不是整卡占用。权重并未减小，所以视觉位置变少时，两列也没有按同样比例下降。

这是工作站上的串行对照。[三档记录](../../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md)保存了版本、预热后保留的输入和其他计量条件。

**练习：** 任选两档，用下方算例记录实际视觉位置、输出长度、生成中位时间和两类峰值；再用[自动检查报告](../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)找一次截断或图文分数变化，写下一条需要回到图像核实的事实。图文匹配分数只提示去哪里查，不能代替事实核对。

<details>
<summary>复算代码：把同一档的输入、输出和资源合成一行</summary>

从仓库根目录运行下面的代码，只读取已保存的 JSON，不需要图片、模型权重或 GPU。

```python
import json
from statistics import median
from projects.image_text_retrieval.generation_budget import REFERENCE, summarize
from projects.image_text_retrieval.automatic_caption_checks import build_checks

report = json.loads(REFERENCE.read_text(encoding="utf-8"))
checks = build_checks(report)
flags_by_budget = {item["budget"]: item for item in checks["conditions"]}
print("model:", report["common"]["model_id"])
print("revision:", report["common"]["revision"])
print("manifest:", report["common"]["manifest_sha256"])
print("decode:", report["common"]["decode"])

budget_rows = []
for condition in report["conditions"]:
    summary = summarize(condition["calls"])
    positions = [item["counts"]["language_visual_positions"]
                 for item in condition["diagnostics"]]
    memory = condition["memory"]["measured"]
    row = {
        "budget": condition["budget"],
        "visual_positions": (min(positions), max(positions)),
        "output_tokens_median": median(call["output_tokens"] for call in condition["calls"]),
        "generate_median_seconds": summary["median_seconds"],
        "generate_p95_seconds": summary["p95_seconds"],
        "peak_allocated_GiB": memory["cuda_peak_allocated_bytes"] / 2**30,
        "peak_reserved_GiB": memory["cuda_peak_reserved_bytes"] / 2**30,
        "cap_count": flags_by_budget[condition["budget"]]["cap_count"],
        "independent_images": summary["independent_images"],
    }
    budget_rows.append(row)
    print(row)
print("factual_review_status:", checks["factual_review_status"])
```

读结果时分开看三项：

- **输入和输出：** 送入语言模型的视觉位置分别是 54—56、228—247、1036—1080；输出长度中位数是 27.5、32、32。
- **计数的分母：** 每档有 10 张独立图片。`cap_count` 是达到长度上限且没输出结束标记的图片数，分别为 4、6、6；耗时则来自同一批图片的 30 次调用。
- **事实核对：** `factual_review_status` 为 `not_reviewed`；这段代码也不计算图文匹配分数。

</details>

在对照表里写一句判断：「64 档这次生成更快；必要的图像事实还没核实，目标设备的功耗也没测，先保留原配置。」若要做正式选型，先按[质量验收方案](../../projects/image_text_retrieval/CAPTION_QUALITY.md)确定独立测试数据、质量下限与资源目标，再生成候选结果。本次没有预设采用门槛。

## 根据设备和任务写出资源预算

先记录目标设备可用内存、允许功耗、请求长度和并发量，再为下表各项设置上限。例如，“峰值内存低于 5GB”需要同时写明输入长度、批大小与运行时，才能用于筛选配置：

| 预算 | 需要明确的条件 |
| --- | --- |
| 模型规模 | 参数量、权重精度、是否包含模态编码器 |
| 峰值内存 | 权重、运行时缓存、KV cache、输入张量和框架开销 |
| 延迟 | 预处理、编码、Prefill、Decode 和后处理分别耗时 |
| 吞吐 | 单路还是多路传感器，是否连续流式处理 |
| 功耗 | 峰值功率、平均功率和允许持续运行时间 |
| 存储与更新 | 模型包大小、增量更新和回滚空间 |

设备总内存扣除操作系统、其他进程与运行时占用后，才是模型可以使用的空间。压测时保留这些条件和峰值记录。

### 峰值内存中的权重、缓存与中间张量

可用一个近似分解帮助排查峰值内存：

$$
M_{\text{peak}}
\approx M_{\text{weights}}+M_{\text{modality}}+M_{\text{KV}}
+M_{\text{activations}}+M_{\text{runtime}}.
$$

多模态输入还会增加 $M_{\text{modality}}$：高分辨率 patch、长音频窗口或多通道传感器 token 都会增加编码和上下文处理开销。先定位峰值来自哪部分，再选择权重量化、输入压缩或缓存调整。

### 四个可以压缩的位置

<span id="_1-输入表示"></span>
<span id="_2-模态编码器"></span>
<span id="_3-跨模态接口"></span>
<span id="_4-语言模型与运行时"></span>
<span id="与-dsp-量化的思想对照"></span>

| 改哪里 | 例子 | 优先检查什么 |
|---|---|---|
| 输入表示 | 降低采样率、缩短窗口、减少 patch | 短促提示音是否还能定位，小字或小物体是否还能辨认 |
| 模态编码器 | 换小模型、剪枝或蒸馏 | 保留信号细节的能力，以及独立的编码耗时 |
| 跨模态接口 | 逐位置投影改变向量维度；池化或合并减少送入语言模型的位置数 | 向量形状、实际位置数、生成质量与 Prefill 耗时 |
| 语言模型与运行时 | 量化、调整 KV cache 或更换后端 | 生成输出、内存和解码代价 |

一个接口模块可以同时做投影和合并，记录时仍把向量维度和位置数分开，见 [7.3 的形状对照](../07_multimodal_llm/03_multimodal_architecture.md#案例-检查编码器与语言模型之间的序列接口)。和 DSP 的采样与量化一样，先说清哪些任务信息必须保留，再选资源预算。如果链路还有空间解码器或语言生成模块，按阶段记录耗时和输出，才能定位是输入细节还是输出细节先退化。

## 联合验收矩阵

先按 [8.1](04_evaluation_benchmark.md#baseline-reference-truth) 固定比较基线，例如目标设备上的现用配置。若要单独检查降精度的影响，再加入较高精度参考。质量仍按任务标注或原始观测核验；在比较前，根据任务和设备要求从下面的清单选出必测指标，并定下门槛。

| 层级 | 示例指标 | 典型失败 |
| --- | --- | --- |
| 信号侧 | 事件召回、频率误差、检测概率 | 输入压缩删除短时或弱信号 |
| 对齐侧 | Recall@K、匹配准确率、时间定位 IoU | 信号和文本仍可编码，但对应关系漂移 |
| 任务侧 | 问答正确率、字段准确率、事实—证据一致性 | 输出流畅但没有信号证据 |
| 系统侧 | 峰值内存、TTFT、实时因子、功耗 | 单样本可运行但连续流不稳定 |

图像描述的音频召回项填「不适用」；若要求测目标设备功耗而手里只有工作站计时，则填「应测但未测」，整组配置仍「待验收」。质量与设备数据分别填写，以全部必测项达到预定门槛作为通过条件。

例如，新配置即使能在设备上运行，也可能仍把「后半段响起」配成「前半段」。用检索错例检查配对，用设备记录检查内存和延迟；若设备跑不动，再查硬件算子、带宽、缓存或运行时。

### 用同一张记录表比较基线与候选

先选定一个任务，再填写下表；图文检索、音频匹配与描述生成各用自己的质量指标，分别比较各自的基线与候选，不跨任务按总分排序。

| 记录项 | 基线与候选都填写什么 |
|---|---|
| 任务与配置 | 样本 ID、划分、模型/数据版本、输入处理、精度、解码与本次改动 |
| 任务质量 | 指标、样本分母、逐条错误；生成另记结束标记、截断与已核实事实范围 |
| 数据载荷 | 权重、尺度、特征或输入张量分别多少字节，说明是否包含文件与框架开销 |
| 运行内存 | 进程 RSS 或 CUDA 已分配/保留峰值，标明设备、阶段与单位；不适用与应测但未测分开记录 |
| 耗时 | 预热、重复次数、实际输出长度、计时起止和中位数/分位数 |
| 采用与回退 | 预先设定的质量下限和资源目标、是否通过、缺少的证据及恢复配置 |

[1.8 的两路读数对照](../01_dsp/08_matrix_decomposition.md#task-information-retention)保留了超过 99.99% 的总能量，第二路原先越过阈值的尖峰却不再报警。比较部署配置时，也分别填写数组载荷、运行内存和任务结果。

<a id="进阶任务-把表示压缩与模型精度一起验收" name="进阶任务-把表示压缩与模型精度一起验收"></a>

## 可选：在目标设备联合验收输入预算与模型精度

接入真实编码器与语言模型后，再为端侧音频识别或传感器诊断制定完整预算，比较：

1. 保留更多信号 token、使用更低精度权重；
2. 压缩信号 token、使用较高精度权重。

估算权重内存和输入 token 数，为所选任务列出要保留的质量证据和目标设备必须测的资源，再在目标设备比较两档配置。上面的记录可直接回放；要运行本节对照，需先准备真实模型与目标设备。

---

**上一节：** [8.5 生产系统设计](05_production_system.md)  
**返回：** [第 8 章首页](README.md)
