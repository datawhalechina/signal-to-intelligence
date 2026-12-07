# 从信号到智能：写给工程师的大模型教程

本教程面向有信号处理、通信、控制等相关背景的工程师和学生。学过相关课程就可以从熟悉的问题入手，用信号表示、观测匹配和历史预测理解大模型，再看图像、音频怎样与文字匹配、参与生成。

例如，相关检测和注意力都可以用内积打分；前者用分数来做判决，后者把分数变成权重，用来汇总各来源的信息。

## 从哪里开始

只读正文和看现成结果，不用配置本地环境。从你现在想弄懂的问题开始：

| 我想了解 | 直接进入 |
|---|---|
| 想从熟悉的信号入手 | [第 1 章频谱练习](/01_dsp/#最低实践任务)：改一个音调，看哪条谱峰移动 |
| 熟悉信号检测，想看它和注意力有什么联系 | [4.1 相关检测与注意力对照](/04_transformer/01_attention#correlation-and-qk)：分清用什么打分、打完分做什么 |
| 想看大模型怎样训练和生成 | [5.1 训练与生成实验](/05_llm_basics/01_pretraining#tiny-attention-lm)：用教学模型 `TinyAttentionLM` 复算一项损失，跟踪一步生成 |
| 想看图像或音频怎样匹配文字 | 选 [7.1 图文检索](/07_multimodal_llm/01_vision_language#图文检索实践-先看排名-再选择是否训练)或 [7.2 音频匹配](/07_multimodal_llm/02_signal_language_alignment#最低实践任务)，找一个匹配错例 |
| 想看模型怎样根据图像生成文字 | [7.5：对照同一张图的两条生成描述](/07_multimodal_llm/05_applications#caption-replay) |

想系统阅读，见[学习路径与练习](/00_introduction/02_learning_plan)；想马上动手，跳到[运行第一个实验](#运行第一个实验)。同一实验已有 Notebook 时，可按 [Notebook 指南](../notebooks/README.md)选择入口。

![从信号表示、时空对应与历史预测，比较可学习表示、跨模态匹配与语言生成](public/diagrams/readme-thought-transfer.svg)

三条虚线分别对照表示、对应关系和基于历史的条件预测，不表示算法等价。

## 运行第一个实验

使用 Python 3.10 或更高版本。以下命令适用于 Linux、macOS 或 WSL2，安装阶段需要网络：

已有仓库时，直接进入根目录，从创建虚拟环境开始。

```bash
git clone https://github.com/datawhalechina/signal-to-intelligence.git
cd signal-to-intelligence

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python code/ch04_transformer/self_attention.py --output data/generated/quickstart/self_attention.png
```

**运行成功时，**终端显示 `(8, 32)` 的输出形状，本次图写到 `data/generated/quickstart/self_attention.png`。图的下排是前两个注意力头；对照两张图的同一行，看它们怎样给各来源分配权重。实验使用 CPU、合成输入和预设投影，不下载模型或数据，也不训练模型。

可选练习：[对照改输入与移除因果掩码的影响](/04_transformer/#最低实践任务)。完整 Quickstart 见[根目录 README](https://github.com/datawhalechina/signal-to-intelligence/blob/main/README.md#本地运行)，其他环境见[环境配置](/appendix/B_environment_setup)。

## 学习主线

第 1—5 章建立基础，再按任务选路线：文本应用走 **6 → 8**，多模态走 **7 → 8**。已有基础可[按目标跳读](/00_introduction/02_learning_plan#按目标选择)。

![从信号处理到智能系统的教程主线](public/diagrams/tutorial-roadmap.svg)

窄屏可打开[竖版路线图](public/diagrams/tutorial-roadmap-mobile.svg)。各章的概念联系见[跨章节概念对应图](/00_introduction/01_overview#四条跨章节连接)，正文、代码和项目的使用顺序见[学习与实践路径图](/00_introduction/03_how_to_use_this_tutorial#按什么顺序阅读和实践)。

## 章节目录

| 章节 | 回答的问题 | 核心内容 |
| --- | --- | --- |
| [第 0 章：导论](/00_introduction/) | 如何使用这套教程？ | 定位、学习路径、结构和工具 |
| [第 1 章：DSP 基础](/01_dsp/) | 怎样分析频率、滤除噪声、检测信号和估计参数？ | 时频表示、滤波、随机信号、检测与估计 |
| [第 2 章：优化与机器学习](/02_optimization/) | 怎样定义预测误差、更新参数并检查测试结果？ | 损失、梯度、传统机器学习和数值方法 |
| [第 3 章：深度学习快速通道](/03_deep_learning_fast/) | 卷积核怎样从数据中学习，递推状态怎样保留历史？ | CNN、序列建模、检测和 Transformer 桥接 |
| [第 4 章：Transformer](/04_transformer/) | Q/K/V 怎样计算聚合结果，位置与掩码怎样影响输出？ | Q/K/V、多头注意力、位置和架构 |
| [第 5 章：LLM 基础](/05_llm_basics/) | 怎样用下一 token 目标训练模型，再逐步生成文本？ | 预训练、数据、微调、对齐和评估 |
| [第 6 章：LLM 应用](/06_llm_applications/) | 何时修改提示、微调参数、检索资料或调用工具？ | Prompt、微调、RAG、Agent 和系统设计 |
| [第 7 章：多模态 LLM](/07_multimodal_llm/) | 图像、音频怎样匹配文本，模态表示怎样用于语言生成？ | 视觉与音频编码、对齐和语言接口 |
| [第 8 章：工程实践与部署](/08_llm_engineering/) | 怎样压缩模型、测量内存与延迟，并处理运行失败？ | 压缩、推理、评估、监控与端侧测量 |

## 项目实践

按任务选择项目，比较基线、指标与错误案例：

| 项目 | 实践内容 | 默认入口与额外条件 |
|---|---|---|
| [信号检测](../projects/signal_detection/README.md) | 检测方法、噪声与误报漏报 | 默认 CPU 离线 |
| [视觉检测](../projects/vision_detection_comparison/README.md) | 比较 YOLO/DETR 的查准率、召回率和延迟 | 需权重、标注图片与额外依赖 |
| [空间感知](../projects/spatial_perception/README.md) | 合成相机的位姿、三角化与深度误差 | 默认 CPU 离线 |
| [日志分类](../projects/prompt_comparison/README.md) | 不提供示例、提供示例与 LoRA 更新后的分类结果 | 默认离线回放；重新推理与训练需权重及额外依赖 |
| [图文检索与生成](../projects/image_text_retrieval/README.md) | 正确描述排第几；两档视觉预算下的描述、耗时和显存 | 默认跑合成检索；[回放描述](/07_multimodal_llm/05_applications#caption-replay)读取旧结果；重新生成需图片和权重 |
| [音频事件](../projects/audio_event_detection/README.md) | 时频表示、事件识别与文本匹配 | 默认 CPU 离线基线；公开录音与 CLAP 需额外准备 |

项目步骤、结果及验证范围见各项目首页，完整路线见[项目索引](../projects/README.md)。

## 理论、实验与项目的关系

| 目录 | 职责 |
| --- | --- |
| `docs/` | 阅读概念、公式、例子与实验结果分析 |
| `code/` | 保存按章节组织的算法实验和可复用实现 |
| `projects/` | 组织基线、对照、评估、失败分析和报告 |
| `notebooks/` | 用于交互式讲解和参数探索，不复制核心算法 |
| `tests/` | 验证核心行为、项目结构和文档约束 |

从章首页选一项练习，可运行 `code/` 脚本或直接打开项目的基础示例。想比较更多方法、换数据或分析错例，再看[章节项目说明](../projects/README.md)。

## 附录入口

| 需要解决的问题 | 入口 |
|---|---|
| 查公式、补数学前置、辨析术语 | [数学与符号参考](/appendix/A_math_reference)、[数学前置](/appendix/A_math_reference#各章需要哪些数学基础)、[术语表](/appendix/G_glossary) |
| 安装环境或运行章节实验 | [环境配置](/appendix/B_environment_setup)、[代码运行指南](/appendix/C_code_guide) |
| 配置 API、本地模型、数据或远程环境 | [附录首页：按问题查找](/appendix/) |

参与内容贡献、图片制作或发布维护时，再查[贡献与维护入口](/appendix/#参与贡献与查看审核记录)。修改代码或文档后可运行 `make test` 验证仓库；该命令会先同步站点图片。
