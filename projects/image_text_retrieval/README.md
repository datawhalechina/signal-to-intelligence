# 图文检索与生成：表示、对齐与运行开销

按问题选择：[找一个图文错配](#retrieval-route)、[看投影参数怎样学习配对](#alignment-route)，或[直接回放两档 Qwen 图像描述](../../docs/07_multimodal_llm/05_applications.md#caption-replay)。

## 运行项目

在仓库根目录运行，安装核心依赖后只用 CPU，不下载数据或权重：

```bash
python -m projects.image_text_retrieval.main
```

也可使用 `make run-project-image-text-retrieval`。输出保存在 `projects/image_text_retrieval/outputs/`：

```text
outputs/
├── metrics.json
└── image_text_retrieval_summary.png
```

`metrics.json` 保存各基线的双向检索指标和图→文错例。第一次读结果，从 [7.1 的形状错例](../../docs/07_multimodal_llm/01_vision_language.md#项目实践-比较图文配对和表示遗漏的影响)开始。

## 项目要回答什么

检索入门先回答四个问题：

1. 一张图有多个正确描述时，相关性矩阵怎样定义？
2. Image→Text 与 Text→Image 为什么必须分别评价？
3. 表示遗漏形状等局部属性时，困难负样本会怎样影响检索？
4. 图文配对错误怎样传播到排名指标和错误案例？

生成与资源路线继续检查：视觉表示怎样进入语言模型，输入细节和预算改变后，描述中哪些事实保留、哪些运行开销变化。

## 按实验层次选择入口

想比较运行开销，先选定任务，再找同一任务的资源记录。读已有报告不需要加载模型；重新推理时按对应项目说明准备数据、权重与环境。

<a id="retrieval-route"></a>

### 路线一：规则配对、双向检索与错误分析

运行上方默认命令，比较完整属性和缺少形状的两组结果。要分开检查「没表示形状」和「图文绑错」，可再做[配对错例对照](#最低实践任务)。

<a id="alignment-route"></a>

### 路线二：预训练表示与配对训练

| 要比较什么 | 入口 | 运行条件与结果位置 |
|---|---|---|
| 配对怎样更新一个小投影器 | [轻量对齐训练](#轻量对齐训练怎样改变匹配) | CPU 离线，复用合成属性向量 |
| 规则属性与真实图文表示 | [COCO + CLIP 运行协议](COCO_RETRIEVAL.md) | 数据与模型另行准备；成绩见[检索报告](COCO_RESULTS.md) |
| 冻结特征上的参数适配 | [真实投影训练](REAL_ALIGNMENT.md) | 独立训练／验证／测试数据；更新通过与任务收益分别检查 |
| 合成检索的质量与权重载荷 | `python -m projects.image_text_retrieval.system_comparison` | CPU 离线；不是生成模型或真实设备测量 |

<a id="generation-route"></a>

### 路线三：视觉生成、质量检查与资源对照

[回放同一张图的两档 Qwen 描述](../../docs/07_multimodal_llm/05_applications.md#caption-replay)：用已保存的结果核对描述和结束标记。

| 要检查什么 | 入口 | 使用方式 |
|---|---|---|
| 图像细节怎样影响描述 | [BLIP 生成与输入退化](CAPTION_GENERATION.md) | 阅读固定输入和输出；重新推理需缓存模型与数据 |
| 视觉表示怎样进入语言模型 | [Qwen 单图接口](GENERATION_INTERFACE.md) | 按实际张量核对网格、合并和语言输入 |
| 视觉预算怎样改变输出与资源 | [三档运行协议](GENERATION_BUDGET.md)、[实测报告](GENERATION_BUDGET_RESULTS.md) | 区分重新推理与保存结果复算 |
| 程序能自动检查哪些错误 | [自动信号与图文匹配](AUTOMATIC_CAPTION_CHECKS.md) | 先做机械检查，按需要计算缓存 CLIP 匹配分数 |
| 如何演练对象检查，再设计新的质量评价 | [旧结果的词面回放、标注划分与采用门槛](CAPTION_QUALITY.md) | 回放旧描述无需模型或图片；没有新的独立质量成绩 |
| 哪些事实需要少量抽查 | [BLIP 复核方法](CAPTION_REVIEW.md)、[Qwen 复核材料](GENERATION_BUDGET_REVIEW.md) | 按疑点选择，未检查事实不自动算通过 |
| 量化后速度与内存怎样变化 | [CPU 基线](WORKSTATION_BASELINE.md)、[INT8 对照](WORKSTATION_INT8.md)、[内存诊断](MEMORY_DIAGNOSTICS.md) | 区分计时、RSS、输出变化与质量结论 |
| 输入细节与编码位置怎样影响检索 | [CLIP 输入预算](INPUT_BUDGET.md) | 读取保存记录；显式 `--run-model` 才重新推理 |

BLIP 的 [reviewer_01 引导式人工观察](CAPTION_REVIEW_RESULTS.md)已有记录；审阅者提前看过原图并接受助手提问，不能称为独立盲评，系统遗漏检查仍未完成。其他样本的质量与采用状态以各报告为准。

```text
图像集合 ─→ 图像编码器 ─→ 图像向量 ─┐
                                        ├→ 相似度矩阵 → 双向排名 → 指标与错误样本
文本集合 ─→ 文本编码器 ─→ 文本向量 ─┘
```

## 为什么第一版使用合成图像

数据包含 18 张由颜色、形状和背景组合得到的图像，每张图像有两条文本：一条精确描述和一条同义改写。所有图像由 NumPy 本地生成，不需要网络、模型下载或外部许可。

合成数据让困难负样本可以被精确定义：与正确描述只差颜色、形状或背景中的一个属性。隐藏属性只用于构造相关性和错误分析，不代表这套规则编码器可以替代真实视觉语言模型。

## 评价契约

相似度矩阵 $\mathbf S\in\mathbb R^{N_I\times N_T}$ 的行是图像、列是文本。相关性矩阵 $\mathbf R$ 使用相同形状：

$$
R_{ij}=1
\quad\Longleftrightarrow\quad
\text{caption }j\text{ 描述 image }i.
$$

当前数据中每张图有两条相关文本，每条文本只对应一张图。因此：

- Image→Text 每个查询有两个正样本；
- Text→Image 每个查询有一个正样本；
- Recall@K 判断前 $K$ 名中是否至少出现一个正样本；
- MRR 使用第一个正样本名次的倒数；
- Median Rank 反映典型查询需要查看多少候选。

并列分数按候选原顺序稳定排序，以保证实验可复现；但并列顺序不是模型偏好，必须结合困难负样本检查。

## 四个对照基线

| 基线 | 使用的信息 | 目的 |
|---|---|---|
| Random | 不使用图像和文本 | 给出无信息分数基线 |
| Coarse | 颜色与背景，省略形状 | 模拟表示粒度不足 |
| Full | 颜色、形状与背景 | 验证评价层和完整属性表示 |
| Full + pairing errors | 完整表示，但轮换部分文本向量 | 模拟图文配对污染 |

Coarse 与 Full 都是可检查的规则基线：图像侧从像素提取前景颜色、包围框填充率和背景亮度，文本侧解析预设词及同义词。两侧使用预先规定的八维属性坐标：颜色三维、形状三维、背景二维，按属性独热编码后拼接并归一化。对应关系来自规则设计，没有损失优化或参数训练。

Full + pairing errors 保持编码器与原始相关性矩阵不变，只轮换选中文本的向量，模拟检索输入与描述不一致。它验证排名对配对错误的敏感性，不模拟错误配对参与 CLIP 训练后的参数变化。

## 如何解释结果

完整属性基线应该验证评价实现能够找回两种描述；粗粒度基线会把同色、同背景但形状不同的样本映射到同一向量，从而产生并列和错误检索。若加入图文错配后指标下降，说明数据配对质量本身就是对齐系统的一部分。

不要从合成基线推出真实模型性能。进入真实 CLIP 阶段后必须固定模型版本、预处理、文本模板、数据划分和候选集合，并保留相同评价契约。

<a id="最低实践任务" name="最低实践任务"></a>

## 选做：改变图文错配的数量

[7.1 的练习](../../docs/07_multimodal_llm/01_vision_language.md#项目实践-比较图文配对和表示遗漏的影响)只比较完整属性与缺少形状。要单独检查配对错误，再把 `--mismatch-count` 从默认 6 改为 12，保持图像和特征不变，比较两个检索方向。

```bash
python -m projects.image_text_retrieval.main --mismatch-count 12 \
  --output-dir projects/image_text_retrieval/outputs/mismatch_12
```

当前数据有 18 条精确描述，可轮换的数量为 2—18。无污染对照读取 `full_attributes`；该轮换入口不接受 0 或 1。需要保留旧运行时换一个输出目录。

## 后续加深方向

本项目已增加独立的[轻量对齐训练入口](#轻量对齐训练怎样改变匹配)。默认 `main` 仍只运行原有规则基线。

- 复现 [COCO + CLIP 结果](COCO_RESULTS.md)和[独立数据池的真实投影训练](REAL_ALIGNMENT.md)，对照验证损失与测试排名为何不同；
- 在独立训练数据上比较真实编码器特征的小规模适配，不用评价图库调参；
- 加入批量编码延迟、峰值内存与向量存储成本；
- 分组评估颜色、形状、背景、同义改写和困难负样本；
- 复用与音频项目共享的双向检索指标，比较空间属性与时间属性的错误。

## 相关教程

- [2.8 从数据中发现结构](../../docs/02_optimization/08_data_mining_patterns.md)
- [7.1 视觉—语言对齐](../../docs/07_multimodal_llm/01_vision_language.md)
- [6.5 应用流程设计](../../docs/06_llm_applications/05_system_design.md)：定义输入、输出与固定工作流。
- [8.3 量化配置对照](../../docs/08_llm_engineering/01_quantization_distillation.md)：运行 `make run-project-retrieval-comparison`，比较同一任务的质量、权重载荷与本机计时，按验证集条件采用或回退。

## 轻量对齐训练怎样改变匹配

```bash
python -m projects.image_text_retrieval.alignment_training
```

复用 18 张图像和每图两条描述。图像仍由像素规则提取属性，文本仍由预设词表解析；不训练视觉或文本编码器。图像特征先经过固定正交坐标变换，两侧不能再直接按同名坐标匹配。仅用配对数据训练一个 8×8 投影矩阵，共 64 个参数。

按图像分成 12 张训练、3 张验证、3 张测试，同一图像的两条描述保持在同一组。损失仅用训练图像及其精确描述；每次计算两个方向的对比交叉熵。固定学习率 0.1、温度 0.2，训练 300 步，用验证组的对比损失选步数，测试组不参与选择。

默认合成训练仍是每图一条精确描述。损失函数支持显式 `positive_mask`，可计算矩形候选集的等权多正样本目标；接口含义见[训练专题](../../docs/07_multimodal_llm/extensions/multimodal_training_details.md#对比学习目标)。默认合成入口不变；[独立的真实特征训练](REAL_ALIGNMENT.md)使用全部关联描述，已有冻结 CLIP 运行记录。

检索时，测试图像查询全部 36 条描述，六条测试描述查询全部 18 张图像；候选库包括其他组，但测试配对不进入更新。默认种子 42，选中第 21 步：Image→Text Recall@1 从 0 提高至 1，Text→Image 从 1/3 提高至 1。结果只对应三个未参与拟合的属性组合，不代表通用视觉理解或自由文本泛化。

输出 `outputs/alignment_training/metrics.json` 和 `scores.npz`，保存划分、逐步训练与验证损失、初始与选定权重、双向指标、困难负样本及分数矩阵；图片位于根目录 `assets/ch07_alignment_training.png`。用 `--output-dir` 和 `--figure-path` 可保存不同运行结果。

先核对一个参数是否按梯度更新，再观察验证损失最低点为什么未必是最后一步；最后检查正确描述与仅差一个属性的候选之间的分数差。合成图像、手写文本词表和固定坐标变换限定了任务难度，后续替换真实编码器时应保留独立划分与评价流程。
