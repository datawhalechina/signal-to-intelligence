# 从信号到智能：写给工程师的大模型教程

从信号表示、参数学习到语言生成与多模态应用。

本教程面向有信号处理、通信或控制背景的工程师，连接DSP、统计、优化、深度学习、Transformer、LLM和多模态，学习输入表示、参数更新与预测生成。

多模态是重点，思想迁移是特色：用已有的变换、估计和条件预测知识理解可学习表示与语言模型。每章结合机制讲解和CPU轻量实验，项目进一步比较任务效果与运行开销。

## 从哪里开始

| 目标 | 建议入口 |
|---|---|
| 阅读教程 | 初次阅读先看[如何使用本教程](/00_introduction/05_how_to_use_this_tutorial)，再按[学习路径](/00_introduction/02_learning_paths)选择起点 |
| 运行第一个实验 | 见下方[运行第一个实验](#运行第一个实验)；更多脚本见[代码运行指南](/appendix/C_code_guide) |
| 选择项目实践 | 查看[项目实践](#项目实践)，按任务选择项目 |

章节最低实践以各章说明为准；同一实验已有 Notebook 时可选择交互入口，覆盖范围见[Notebook指南](../notebooks/README.md)。需要更多推导时再查专题与数学附录。

## 运行第一个实验

使用 Python 3.10 或更高版本。以下命令适用于 Linux、macOS 或 WSL2，安装阶段需要网络：

```bash
git clone https://github.com/datawhalechina/signal-to-intelligence.git
cd signal-to-intelligence

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
make run-exp-ch04
make test
```

实验使用 CPU、合成输入和预设投影，输出 `(8, 32)` 的上下文表示与注意力权重统计，并生成 `assets/ch04_self_attention.png`。本例不训练模型。

`make test` 会先同步文档图片；未安装可选依赖时，相关测试显示为跳过。

可选练习：[改变输入，比较注意力权重与输出](/04_transformer/#最低实践任务)。完整Quickstart见[根目录README](https://github.com/datawhalechina/signal-to-intelligence/blob/main/README.md#本地运行)，其他环境见[环境配置](/appendix/B_environment_setup)。

## 学习主线

![从信号处理到智能系统的教程主线](/diagrams/tutorial-roadmap.svg)

*章节主图：按上排从左到右、下排从右到左阅读。虚线表示根据评估错误回查数据和模型配置。*

各章的概念联系见[跨章节概念对应图](/00_introduction/03_overview#四条跨章节连接)，正文、代码和项目的使用顺序见[学习与实践路径图](/00_introduction/05_how_to_use_this_tutorial#按什么顺序阅读和实践)。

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
| [视觉检测](../projects/vision_detection_comparison/README.md) | YOLO/DETR 的质量与延迟 | 需权重、标注图片与额外依赖 |
| [空间感知](../projects/spatial_perception/README.md) | 合成相机的位姿、三角化与深度误差 | 默认 CPU 离线 |
| [日志分类](../projects/prompt_comparison/README.md) | 零样本、示例提示与LoRA更新的分类结果 | 默认离线回看记录；真实推理与训练需权重及额外依赖 |
| [图文检索与生成](../projects/image_text_retrieval/README.md) | 图文匹配、视觉条件生成与质量—资源对照 | 默认 CPU 离线基线；真实模型需数据、权重及对应环境 |
| [音频事件](../projects/audio_event_detection/README.md) | 时频表示、事件识别与文本匹配 | 默认 CPU 离线基线；公开录音与 CLAP 需额外准备 |

项目步骤、结果及验证范围见各项目README，完整路线见[项目说明](../projects/README.md)。

## 理论、实验与项目的关系

| 目录 | 职责 |
| --- | --- |
| `docs/` | 阅读概念、公式、例子与实验结果分析 |
| `code/` | 保存按章节组织的算法实验和可复用实现 |
| `projects/` | 组织基线、对照、评估、失败分析和报告 |
| `notebooks/` | 用于交互式讲解和参数探索，不复制核心算法 |
| `tests/` | 验证核心行为、项目结构和文档约束 |

章节最低实践可复用 `code/` 脚本或项目基础入口；项目再按任务增加方法、数据与错误分析。按章首页选择路线，项目层次见[章节项目说明](../projects/README.md)。

## 附录入口

- [附录 A：数学与符号参考](/appendix/A_math_reference)
- [附录 B：环境配置](/appendix/B_environment_setup)
- [附录 C：代码运行指南](/appendix/C_code_guide)
- [附录 D：数学前置导航](/appendix/D_math_quick_reference)
- [附录 E：项目维护说明](/appendix/E_project_maintenance)
- [附录 F：图像与可视化规范](/appendix/F_visual_guide)
- [附录 G：术语表](/appendix/G_glossary)
