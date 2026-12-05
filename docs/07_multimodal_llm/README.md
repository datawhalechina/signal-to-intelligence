# 第 7 章：多模态 LLM

从第 1 章的信号表示和第 4 章的注意力出发，学习图像、音频怎样与文本匹配、参与生成，再进入第 8 章比较资源开销。视觉与音频是主要实例，IMU 和振动用于讨论输入通道与事件定义的迁移。

![多模态 LLM 系统主线](../public/diagrams/ch07-multimodal-system-map.svg)

*章节主图：沿箭头查看观测、表示、编码、语言对齐与任务接口；下方分别记录识别、文本匹配、生成结果和设备开销。*

## 小节目录

从第5章接入本章时，先对照三种接口：文本LLM根据文字前缀预测，双编码器比较图文匹配，视觉条件生成让语言模型读取观测表示。检索是独立任务分支，并非生成模型必须经历的阶段。

<div class="concept-diagram" tabindex="0" role="region" aria-label="文本预测、图文检索和视觉条件生成对照，可横向滚动">

![文本LLM、图文检索与视觉条件生成的输入和任务接口](../public/diagrams/ch07-text-to-multimodal.svg)

</div>

[打开 SVG 原图](../public/diagrams/ch07-text-to-multimodal.svg)

图像匹配从 7.1 进入；熟悉波形与时频分析的读者也可直接进入 7.2 的音频匹配。视觉条件生成则结合第 4.4 节与第 5.1 节，按 7.3 的模型接口、7.4 的输入预算和 7.5 的任务评价阅读。任务所需的视觉观测与指标见 [7.1](01_vision_language.md#分别检查图文匹配、区域定位与空间测量)。

最低实践从可控表示与配对开始，图像和音频任选一条。小投影训练与 [COCO/CLIP 真实检索](../../projects/image_text_retrieval/COCO_RESULTS.md)按需要选做。生成任务见 [7.5](04_applications.md)：改变图像细节，比较描述中的对象、属性和关系；运行开销见 [8.1](../08_llm_engineering/04_evaluation_benchmark.md#workstation-cpu-baseline)。

| 小节 | 要回答的问题 |
|---|---|
| [7.1 视觉—语言对齐](01_vision_language.md) | ViT patch、双编码器与语言生成接口怎样配合？ |
| [7.2 非视觉信号—语言对齐](02_signal_language_alignment.md) | 波形、频谱与时频表示怎样匹配文本？ |
| [7.3 多模态架构](02_qwen_vl.md) | 视觉编码器、投影器与语言模型怎样连接？ |
| [7.4 高分辨率处理](03_high_resolution.md) | 缩放、分块和 token 预算怎样影响小目标与开销？ |
| [7.5 多模态应用](04_applications.md) | 文档、问答和检索怎样组织输入与输出？ |
| [7.6 预测与错误对照](05_case_studies.md) | 怎样用已有结果区分表示遗漏、配对、训练与压缩错误？ |

[7.4 的CLIP输入对照](03_high_resolution.md#clip-input-budget)分别改变图像细节与编码网格，比较检索质量和计算开销。

继续到语言生成时，可读 [7.4的Qwen三档案例](03_high_resolution.md#generation-budget-case)，观察实际视觉位置与句子怎样变化，再到 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)比较延迟和显存。真实模型实验的依赖与Notebook覆盖见[代码指南](../appendix/C_code_guide.md#qwen-generation-budget)。

## 最低实践任务

### 比较表示粒度与文本配对错误

选图像或音频中的一条路径，完成表示实验和对应检索项目：

```bash
python code/ch07_multimodal_llm/vit_patches.py
python -m projects.image_text_retrieval.main
# 或选择音频路径，两条路径任选其一
python -m projects.audio_event_detection.main
```

图像路径用 [7.1 的 patch 对照](01_vision_language.md#vit-如何把图像变成-patch-序列)，音频路径用 [7.2 的窗口对照](02_signal_language_alignment.md#最低实践任务)，改变一次参数并保存表示数量与细节或时间定位的变化。再运行对应检索项目，记录固定候选集中的双向 Recall@1、一个困难负样本及其错误原因。前者检查表示粒度，后者使用项目自带编码器检查匹配，不把修改 patch/窗口后的结果直接当成检索模型输入。

完成标准：能够区分表示遗漏与文本配对错误，并说明候选集和双向指标。具体步骤见[图文检索项目](../../projects/image_text_retrieval/README.md)或[音频事件与语言对齐项目](../../projects/audio_event_detection/README.md)。完成一条路径即可，不要求重复运行另一条路径。

### 可选训练：用配对数据训练小投影器 {#进阶-用配对数据训练小投影器}

需要核对“对应关系怎样通过训练改变”时，继续运行 `python -m projects.image_text_retrieval.alignment_training`。检查一次参数更新、验证集选择的步数与测试检索变化，详见 [7.1](01_vision_language.md)。这是独立的图像投影训练任务，不计入音频路径的最低完成条件；两条路径共享的训练思想是用配对目标更新映射，再用独立样本检查结果。

噪声失配和可选真实录音实验见 [7.2](02_signal_language_alignment.md#项目实践-用音频检验非视觉对齐链路)。

可选的 [CLAP音频—文本对照](../../projects/audio_event_detection/REAL_ENCODER_COMPARISON.md)使用同一批32条测试录音和八条文本，比较原型基线与预训练编码器，并观察措辞变化。该实验需另备模型缓存。

## 代码实验

| 入口 | 实际执行什么 |
|---|---|
| [`vit_patches.py`](../../code/ch07_multimodal_llm/vit_patches.py) | 图像分块与位置排列 |
| [`clip_similarity.py`](../../code/ch07_multimodal_llm/clip_similarity.py) | 随机向量的相似度计算，未读取图像或训练模型 |
| [`high_resolution_processing.py`](../../code/ch07_multimodal_llm/high_resolution_processing.py) | 根据尺寸与 patch 网格计算 token 数 |
| [`clip_alignment_demo.py`](../../code/ch07_multimodal_llm/clip_alignment_demo.py) | 预训练 CLIP 推理，需额外依赖与模型权重 |

两个项目的默认基线使用规则或模板建立属性对应；`alignment_training` 训练小投影器。按表中任务选择实验，完整脚本、依赖及图片清单见[代码运行指南](../appendix/C_code_guide.md)。

## 专题阅读

| 继续研究的问题 | 阅读入口 |
|---|---|
| 一图多描述怎样构造目标，哪些参数参与更新 | [配对数据与对齐训练](extensions/multimodal_training_details.md) |
| OCR、检索与工具怎样传递区域、坐标与来源 | [多模态组件交接](extensions/multimodal_applications_advanced.md) |
| 固定模板在噪声和频率变化下怎样失败 | [音频鲁棒性对照](../../projects/audio_event_detection/README.md#固定模板在噪声与频率失配下会怎样) |
| 合成实验怎样进入真实录音验证 | [7.2 真实录音](02_signal_language_alignment.md#真实录音验证-类别原型能迁移到什么程度) |
| 压缩后哪些事件或匹配错误重新出现 | [8.6 时间分箱对照](../08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么) |
