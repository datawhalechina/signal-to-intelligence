# 7.6 用已有预测检查表示、配对与压缩错误

**核心问题：** 指标变化来自表示遗漏、配对错误、训练更新，还是压缩？怎样用原始预测区分？

在 [7.5](05_applications.md) 选定任务指标后，回到一条检索错例：一张红色方形图的首位描述却是「红色圆形」。先查表示里有没有形状，再查用来计算排名的向量和描述是否对应正确的图。如果漏了形状，就只改表示再比一次；如果配对有误，就先修对应关系再比。

先保存原始预测，每次只改一个条件，再用排名、属性或答案里的事实对照前后差别。下面从这条方形图的错配开始；音频、压缩和生成的例子可按任务回查。

## 图文检索：从错误排名判断缺失了什么

先看规则基线的错例：浅色背景上的红色方形 `red-square-light`，在去掉形状属性的表示下，首位描述是浅色背景上的红色圆形 `red-circle-light-exact`。已有的 [7.1 合成检索记录](01_vision_language.md#项目实践-比较图文配对和表示遗漏的影响)使用固定的 18 张图和 36 条描述；如果已跑过实验，可在 `outputs/metrics.json` 核对这条预测。

形状错配有两种可能：向量里没有形状，或者描述绑到了另一张图。本次去掉了形状属性，浅底红方形和浅底红圆形在保留的属性上相同；给固定编码器增加同类样本也补不回这一维。如果表示里已有形状，就核对图像与描述的对应关系。一张图可能有多条正确描述，要查相关性矩阵标出的全部正配对，不能只看对角线。

训练入口另将图像按 12／3／3 分组，只更新投影器并用验证损失选步数。默认第 21 步的测试 Image→Text Recall@1 从 0 变为 1，Text→Image 从 1/3 变为 1；仅涉及三个测试属性组合。核对 `outputs/alignment_training/metrics.json` 的初始与选定权重、排名和分数间隔；不能把规则基线与训练模型的不同输入坐标直接混作同一准确率提升。

图和详细条件见 [7.1](01_vision_language.md)。若要重新生成本地记录，可按需要分别运行 `make run-project-image-text-retrieval` 或 `make run-project-alignment-training`；首读不需要训练投影器。

在[真实 CLIP 特征的投影训练](../../projects/image_text_retrieval/REAL_ALIGNMENT.md)中，两个测试图片的首个正描述仍在第 1 位，但其他正描述向后移动，图→文 mAP 从 0.996667 降到 0.989333。先比较全部正例排名，再判断“没变”或“改善”：Recall@1 相同不能说明完整排序相同，验证损失下降也不保证测试检索改善。

## 音频检索：时间遗漏和模板失配怎样区分

先看[合成音频记录](02_signal_language_alignment.md#项目实践-用音频检验非视觉对齐链路)：整段幅度谱把后半段的低频稳态音 `tone-low-late` 排给了前半段的描述 `tone-low-early-exact`，错的是时段。在固定候选集里，幅度谱基线 Recall@1 为 0.5，保留时频结构的模板基线为 1。精确循环时移不改变整段幅度谱；增加同频模板也找不回已丢失的时段。

噪声与频率偏移实验保持模板不变，逐项检查事件、速率档位与时段。联合准确率下降只说明至少一项出错，应先看属性记录再提出改动。条件、图和数值见 [7.2](02_signal_language_alignment.md)。需要复跑时再选择 `make run-project-audio-event-detection` 或 `make run-project-audio-robustness`。

可选真实录音结果来自 ESC-10 四类的 32 条测试记录：准确率 23/32、宏平均 F1 为 0.7147。这是类别原型基线，不是自由文本对齐；数据划分、错误录音与双向检索结果见[原始结果报告](../../projects/audio_event_detection/REAL_AUDIO_RESULTS.md)。声学原因仍需逐条试听和受控对照，不能只按类别名称归因。

同批录音的[冻结 CLAP 对照](../../projects/audio_event_detection/REAL_ENCODER_COMPARISON.md)中，两条固定措辞都没有改变类别预测，但同类余弦分数最大差约 0.1502。先区分“分数变化”和“首位结果变化”，再判断文字是否影响匹配；也不能由本次四类满分断言未知类别、否定句或混合事件同样可靠。

## 压缩对照：资源减少后哪些错误重新出现

先查[已经保存的时间分箱结果](../08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么)或[权重量化对照](../08_llm_engineering/01_quantization_distillation.md)，任选一种压缩对象。需要重算合成对照时再选择 `make run-project-audio-compression` 或 `make run-project-retrieval-comparison`。

| 对照 | 固定什么 | 查看什么 |
|---|---|---|
| 时间分箱减少 | 音频、模板与候选文本 | 时段混淆、检索排名、数组字节数 |
| 投影权重量化 | 选定模型、划分与候选库 | 量化误差、验证条件、测试排名与权重载荷 |

分别记录数组载荷、本机NumPy耗时和设备峰值内存，按各自单位与测量范围解释结果。测量方法与采用条件分别见 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md)和 [8.3](../08_llm_engineering/01_quantization_distillation.md)。

## 生成对照：细节遗漏与无依据补充怎样区分

[图像描述的助手检查](../../projects/image_text_retrieval/CAPTION_GENERATION.md#固定前三张的逐项复核)中，图 285 的低细节版本生成“木桌”，但相应视图没有可见依据；图 785 的输出不再描述红色外套；图 872 的“投球”动作也无法由该输入核实。分别记录未提到的属性、证据不足的动作和新增的场景说法，避免把所有文本变化都标成同一种错误。

这三张是预先固定的复核样本，其余七张未做图像事实的逐项复核；不能由局部观察计算总体错误率。图像描述与 VQA 的错误可以借用这种记录方法，但必须回到各自的输入和任务标注验证。

## 将错误分析迁移到文档、图表和多语言

选读练习：从文档、图表或多语言任务中选一项，按[系统组合专题](extensions/multimodal_applications_advanced.md#文档、图表与多语言任务的迁移练习)保存原始输入与组件交接记录，再分析实际预测。专题提供流程设计，模型结果由所选任务另行测量。

<a id="independent-evaluation" name="independent-evaluation"></a>

## 要决定采用哪种配置时，用独立样本评价

上面的错例帮助定位问题。改完配置后，用开发样本选择参数，再用没有参与选择的样本看错例是否减少。按任务复用下表的划分和评价方式：

| 任务 | 入口 | 评价前固定什么 |
|---|---|---|
| 图文检索 | [COCO／CLIP 检索](../../projects/image_text_retrieval/COCO_RETRIEVAL.md)和[结果记录](../../projects/image_text_retrieval/COCO_RESULTS.md) | 图片和相配描述、模型修订、预处理、相关性矩阵与双向检索指标 |
| 配对训练 | [冻结 CLIP 特征的投影训练](../../projects/image_text_retrieval/REAL_ALIGNMENT.md) | 按图片划分的数据、可训练参数与选步规则 |
| 音频匹配 | [公开录音与 CLAP 对照](../../projects/audio_event_detection/REAL_ENCODER_COMPARISON.md) | 测试录音、文本、类别映射与双向评价 |
| 视觉条件生成 | [质量验收方案](../../projects/image_text_retrieval/CAPTION_QUALITY.md) | 任务事实、开发／测试划分、自动检查和验收阈值 |

图像描述的旧记录可以用来练习逐条核对，独立质量评价尚未出分。选定视觉配置后，再到 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)比较资源开销。

<span id="本节小结"></span>

**下一章：** [第 8 章](../08_llm_engineering/README.md)
