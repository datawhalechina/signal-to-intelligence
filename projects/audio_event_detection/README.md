# 音频事件检测：从波形表示到语言对齐

**阶段：** 非视觉表示、类别原型与预训练编码器对照

**对应章节：** 1.4 时频分析、3.5 一维信号、7.2 信号—语言对齐  
**状态：** 离线合成基线、显式公开数据准备与首次真实录音验证

第一次做音频匹配，从 [7.2 的时段错例](../../docs/07_multimodal_llm/02_signal_language_alignment.md#最低实践任务)进入。这里查数据设置、运行命令和输出文件；想比较压缩开销，可直接做 [8.6 的分箱对照](../../docs/08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么)。

## 项目要回答什么

本项目依次检查信号识别与文本检索两个环节：

1. 波形中能否识别事件类型、频率或重复速率以及发生时段？
2. 全局频谱丢失时间位置后，会混淆哪些描述？
3. 完整事件属性向量能否支持 Audio→Text 与 Text→Audio 检索？
4. 配对污染会怎样影响两个检索方向和困难负样本间隔？

```text
波形 → 时间/频率/事件表示 → 音频向量 ─┐
                                          ├→ 双向检索 → 指标与错误案例
文本描述 ───────────────→ 文本向量 ─────┘
```

## 为什么先使用合成事件

数据由 NumPy 离线生成，采样率为 8 kHz，包含稳态音、扫频和脉冲列三种事件，每种事件组合低/高速率与前半段/后半段两个发生时段，共 12 条两秒信号。每条信号有一条精确描述和一条同义改写。稳态音为 440/1320 Hz，扫频为 300—700/1000—1800 Hz，脉冲列为每秒 4/8 次；因此 rate 对前两类表示频率档位，对脉冲列表示重复速率。

合成数据可以精确控制困难负样本：两个样本可能只在事件、速率或时间位置上相差一个属性。同一事件的 early/late 样本由同一波形及噪声循环平移一秒得到。整段 FFT 不加额外时间窗，因此平移前后的幅度谱相同；相位仍然携带位移信息，不能把这个结论推广到完整复数频谱或任意裁剪输入。

编码器用干净的固定合成模板匹配观测：频谱基线只比较整段幅度谱，STFT 基线比较保留时间位置的时频幅度图。模板定义了已知事件集合，文本侧通过规则词表映射到相同属性空间。这里没有训练跨模态模型，也没有生成文本；实验验证的是已知词汇下的表示与评价流程。

`event_tokens` 是代码中保留的基线名称，指事件类型、速率档位、发生时段拼接成的七维属性向量，归一化后用于余弦相似度。当前没有事件 token 序列或 LLM 输入；时间信息只有前半段/后半段两档。

## 五个对照基线

| 基线 | 保留的信息 | 用于观察的问题 |
|---|---|---|
| Random | 不使用音频或文本信息 | 无信息排名基准 |
| Timing only | 只保留事件发生在前半段还是后半段 | 仅有时间位置为何不能识别事件 |
| Global magnitude spectrum | 由整段幅度谱匹配事件与速率，无时间属性 | 幅度谱相同的平移样本为何无法区分 |
| STFT → Event attributes (`event_tokens`) | 由时频图匹配事件、速率和发生时段 | 保留时间的事件表示能否支持匹配 |
| Event attributes + pairing errors | 完整表示，但轮换部分文本向量 | 检索输入错配怎样影响排名 |

完整属性基线主要用于验证评价层。真实系统还必须面对背景噪声、混叠事件、标签歧义、设备差异和分布偏移，不能把本项目的合成指标解释成开放世界性能。

配对错误实验保持编码器和原始相关性矩阵不变，只轮换选中文本的向量。因此它检查检索输入与描述不一致时的排名退化，不代表模型已经在错误配对上训练。

## 评价契约

相似度矩阵的行是音频片段，列是文本描述。每条音频有两个正文本，每条文本只对应一条音频。项目与图文检索共享同一套模态无关指标实现：

- Audio→Text 与 Text→Audio 分开报告；
- Recall@1/5/10 判断前若干候选是否包含正样本；
- MRR、平均排名和中位排名刻画排序位置；
- 困难负样本间隔比较最佳正样本与只错一个属性的文本；
- 并列分数使用稳定排序，但必须结合错误案例解释。

## 运行项目

```bash
python -m projects.audio_event_detection.main
```

或：

```bash
make run-project-audio-event-detection
```

输出写入被 Git 忽略的 `outputs/`：

```text
outputs/
├── metrics.json
├── audio_event_alignment_summary.png
├── audio_time_shift_comparison.png
└── audio/                         # 12 个单声道 PCM16 WAV 文件
```

结果图把波形、全局频谱、双向 Recall@1 和三种表示的相似度矩阵放在一起，帮助定位信息在哪一步丢失。

`audio_time_shift_comparison.png` 专门对比同一扫频事件前移和后移后的波形、幅度谱与 STFT。STFT 使用 256 点 Hann 窗、128 点步长，对应 32 ms 窗口与 16 ms 帧移。试听 `audio/` 中的 early/late 文件，核对事件发生时段。WAV 导出统一乘以 0.5，不单独归一化每条信号。

默认结果为：Timing only 双向 Recall@1 为 0.167，Global magnitude spectrum 为 0.5，STFT 事件表示为 1.0，加入四条配对错误后为 0.917/0.833。它们是固定合成候选集上的流程检查结果。

教程配图可复现生成：

```bash
python -m projects.audio_event_detection.main --tutorial-figure assets/ch07_audio_time_shift.png
```

<a id="最低实践任务" name="最低实践任务"></a>

## 选做：换几条音频的文字配对

已能解释 [7.2 的时段错例](../../docs/07_multimodal_llm/02_signal_language_alignment.md#最低实践任务)后，可以另跑一次：把 `--mismatch-count` 从默认的 4 改成 6，保持音频和特征计算不变，比较改配对前后的双向 Recall@1。

```bash
python -m projects.audio_event_detection.main --mismatch-count 6 \
  --output-dir projects/audio_event_detection/outputs/mismatch_6
```

把错配后的结果与默认报告里的 `event_tokens` 对照：表示仍能区分时段，绑定到它的文字却可能换错。

## 固定模板在噪声与频率失配下会怎样

运行独立的鲁棒性实验：

```bash
make run-project-audio-robustness
# 需要更新正文配图时：
python -m projects.audio_event_detection.robustness --tutorial-figure assets/ch07_audio_robustness.png
```

输出 `outputs/robustness_metrics.json` 与 `outputs/audio_robustness.png`。两组实验始终使用原来的干净模板、12 个音频身份与 24 条候选描述，不根据测试条件调整模板：

- 噪声组：在干净信号上加入 −10、0、10、20 dB 的白噪声，每个条件使用 7、42、123 三个随机种子，每条音频独立加噪。SNR 按包含静音区间的整段均方功率计算，并归一化噪声以实现指定功率比。
- 频率组：不加噪，分别把稳态音频率和扫频起止频率乘以 0.9、0.95、1、1.05、1.1；保持事件时段与文本标签不变。脉冲列不变，作为对照。各档仍保留原来的低/高频语义，不模拟跨档标签变化。

运行后对照[第 7.2 节的失配结果与判断练习](../../docs/07_multimodal_llm/02_signal_language_alignment.md#噪声与模板失配-检索满分之后还要检查什么)，检查 JSON 中的预测属性；联合准确率下降只说明至少一项属性出错。

图中的种子最小—最大范围只是三次噪声重复的观测范围，不是置信区间。这个对照展示固定模板的失配风险；真实录音还需要独立测试集、更多设备与环境。优先尝试多频率模板或更稳健的表示，再比较可学习编码器。

## 时间分箱：把检索质量与表示开销放在一起

```bash
make run-project-audio-compression
```

该实验将 124 帧 STFT 分别平均为 124、32、8、1 个时间分箱，查询与固定干净模板使用相同池化。音频输入和候选文本保持不变；默认输出 `outputs/compression_metrics.json`，包含三属性联合准确率、双向检索指标、特征数组与模板库字节数，以及本机预热批次计时和环境信息。

数值对照、计时范围与端侧验收边界统一见[第 8.6 节](../../docs/08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么)。原始 JSON 记录软件环境与计时条件；本机时间值随机器与线程设置变化。

## 从官方固定版本准备四类录音

需要联网；安装好核心依赖后，在仓库根目录显式运行：

```bash
make prepare-project-audio-data
```

默认固定上游提交 `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`，仅获取元数据、LICENSE 和四类共 160 条 WAV，音频内容约 71 MB。录音放在 `data/external/esc10-four-class/`，该目录已被 Git 忽略。程序通过官方 Git 文件树校验每个文件的 blob 哈希，再执行完整音频与划分校验。

已有文件只有哈希一致才复用；发现内容不同会报错并保留文件。中断后重跑相同命令可复用已校验内容。网络仅由本准备入口使用，默认测试与合成实验不联网。

成功后在 `outputs/` 生成 `esc10_manifest.json` 和 `esc10_preparation.json`，后者保存上游版本及逐文件的 Git blob 校验依据。随后可直接运行：

```bash
make run-project-audio-real-baseline \
  ESC_ROOT=data/external/esc10-four-class \
  ESC_MANIFEST=projects/audio_event_detection/outputs/esc10_manifest.json
```

如需其他本地位置，使用 `make prepare-project-audio-data ESC_ROOT=/path/to/esc10-four-class`。上游 LICENSE 与逐条署名保留在数据目录；录音不随教程提交或重新许可。

## 本地真实音频清单校验

`esc10.py` 是独立的数据入口，按[真实音频方案](REAL_AUDIO_PLAN.md)筛选 `dog`、`rain`、`clock_tick`、`chainsaw`。它只检查用户提供的本地 ESC-50 目录，保持合成实验的入口独立。目录需包含：

```text
ESC-50/
├── meta/esc50.csv
├── LICENSE
└── audio/*.wav
```

将下面的路径与 `COMMIT_ID_40_HEX` 替换为本地目录和该版本的完整上游提交号：

```bash
python -m projects.audio_event_detection.esc10 \
  --dataset-root /path/to/ESC-50 \
  --upstream-revision COMMIT_ID_40_HEX
```

或运行 `make validate-project-audio-data ESC_ROOT=/path/to/ESC-50 ESC_REVISION=COMMIT_ID_40_HEX`。

默认要求每类每 fold 八条，共 160 条，按 folds 1—3 / 4 / 5 分为训练、验证、测试。校验内容包括类别与数值标签对应、`esc10` 标志、文件名与元数据一致、实际纳入的四类录音来源不跨 fold、音频文件存在及内容不跨 fold 重复。WAV 必须为完整的 44.1 kHz、单声道、五秒 PCM16；当前适配器不重采样。

固定上游版本的完整元数据存在四个跨类别、跨 fold 的同源记录组，其中两组涉及选中的时钟滴答类别，但另一类别为未纳入实验的时钟闹铃。清单的 `full_metadata_source_audit` 保留全表异常；`source_group_scope` 明确硬性来源隔离检查作用于选中子集。若扩展类别，必须重新检查来源分组，不能沿用本次子集结论。

成功后写入 `outputs/esc10_manifest.json`，保存元数据、LICENSE 和每条选中录音的 SHA-256，以及分组、格式和相对路径。上游提交号是用户声明，程序不联网核验其真实性；哈希记录的是当前本地文件。清单不替代原始许可与逐条署名，需保留数据源中的 LICENSE。

使用显式筛选后的元数据与少量录音做检查时，可加 `--allow-incomplete`；它仍要求四类均存在，元数据中列出的选中录音全部可读。若保留完整官方元数据，仍需准备其中全部 160 条选中录音，不会静默略过缺失文件。该模式放宽数量要求，结果标记为 `inspection_only`，不能当作完整验证集或测试集。

冻结第一次完整清单后，复查时指定原清单，并输出到另一文件：

```bash
python -m projects.audio_event_detection.esc10 \
  --dataset-root /path/to/ESC-50 \
  --upstream-revision COMMIT_ID_40_HEX \
  --expected-manifest projects/audio_event_detection/outputs/esc10_manifest.json \
  --output projects/audio_event_detection/outputs/esc10_verified.json
```

文件内容、元数据、许可、划分或声明版本变化都会报错。输出禁止写入原始数据目录，也禁止覆盖待核验的冻结清单。失败时不生成新报告。

## 本地录音的类别原型与检索基线

清单校验完成后运行：

```bash
python -m projects.audio_event_detection.real_baseline \
  --dataset-root /path/to/ESC-50 \
  --manifest projects/audio_event_detection/outputs/esc10_manifest.json
```

或使用 `make run-project-audio-real-baseline ESC_ROOT=/path/to/ESC-50 ESC_MANIFEST=projects/audio_event_detection/outputs/esc10_manifest.json`。命令会重新校验本地文件与冻结清单；默认只接受完整清单。部分数据仅可显式加 `--allow-inspection` 检查流程，输出保留 `inspection_only` 标记。

预处理使用抗混叠多相重采样，将完整五秒录音从 44.1 kHz 转为 16 kHz。以 25 ms Hann 窗、10 ms 帧移、512 点 FFT 提取功率谱，平均到 32 个等宽频带并取对数。比较全局时间平均与八个相邻时间分箱两种特征；不使用合成事件的模板。

folds 1—3 用于拟合特征均值、标准差与四类原型，fold 4 按宏平均 F1 选择特征配置，并列时优先选全局特征。选定后不重新拟合，只将该配置用于 fold 5。随机类别分数作为独立对照，种子为 42。

输出 `outputs/real_baseline.json`，包含冻结清单哈希、固定文本、各划分文件名、验证集选择依据、标准化参数与原型、测试集原始类别分数、混淆矩阵和错误录音 ID。分类报告准确率与宏平均 F1；检索报告双向 Recall@1/3、MRR、mAP 和显式相关性矩阵。

每类有两条固定文本，得分均来自对应类别原型。Audio→Text 的两个同类文本都是正样本，Text→Audio 的所有同类录音都是正样本；没有自由文本编码器。这里验证的是有监督类别匹配，不能当作零样本或实例描述检索。mAP 使用全部正样本，Recall@K 使用前 K 名至少命中一个正样本的查询命中率，并列分数沿候选原顺序排序。

已完成固定版本四类共 160 条录音的真实运行。验证集选中全局频带特征；32 条测试录音的分类准确率为 23/32，宏平均 F1 为 0.7147，完整指标、失败案例与来源审计见[首次真实结果](REAL_AUDIO_RESULTS.md)。特征数组字节数不等于峰值内存，当前没有端侧硬件验收结果。

结果图可从已有报告生成，不会重新训练或重新评价：

```bash
python -m projects.audio_event_detection.real_report --output assets/ch07_real_audio_baseline.png
```

## 同一录音上的音频—文本编码器对照

原型基线的两条类别文本共用分数；可选的 [CLAP 对照](REAL_ENCODER_COMPARISON.md)改为分别编码录音与原来的八条英文文本。保持冻结清单、32 条测试录音与多正样本指标不变，报告每个模板的预测变化，不用测试成绩选择模板。入口为 `python -m projects.audio_event_detection.real_encoder`，需要额外依赖与固定模型缓存；默认离线实验不变。

已完成同一清单上的真实运行与离线复跑：CLAP 在 32 条测试录音上分类为 32/32，原型为 23/32；双向排名与模板对照见[完整记录](REAL_ENCODER_COMPARISON.md)。两次特征和分数一致；固定四类匹配不等于任意文本查询或开放词汇泛化。

## IMU 与振动信号怎样迁移

IMU 和振动信号在本教程中只是迁移示例，不新建并行课程线。迁移时保留相关性矩阵、双向检索指标和错误分析，只替换：

- 音频波形为多通道加速度与角速度窗口；
- 音频事件属性为动作、姿态变化、冲击或设备状态；
- 频率/重复速率特征为通道相关性、姿态变化量和振动频带；
- 文本描述为可由传感器证据支持的状态或事件说明。

姿态、轨迹和行为标签通常是估计结果，不应写成 IMU 直接测得的物理量。

## 后续加深方向

- 在现有噪声与频率失配对照上增加重叠事件与采样率变化；
- 比较波形编码器、梅尔谱编码器和音频 Transformer；
- 接入带许可证说明的真实环境声音小数据集；
- 加入事件时间定位指标，而不只做片段级检索；
- 记录编码延迟、token 数、峰值内存和端侧资源预算。

## 相关教程与项目

- [1.4 时频分析](../../docs/01_dsp/04_time_freq.md)
- [3.5 序列建模与一维信号](../../docs/03_deep_learning_fast/05_sequence_models_and_1d_signals.md)
- [7.2 从非视觉信号到语言对齐](../../docs/07_multimodal_llm/02_signal_language_alignment.md)
- [图文检索对照项目](../image_text_retrieval/README.md)
