# 从信号到智能：写给工程师的大模型教程

从信号表示、参数学习到语言生成与多模态应用。

本教程面向有信号处理、通信或控制背景的工程师，连接 DSP、统计、优化、深度学习、Transformer、LLM 和多模态。先解释机制，再通过 CPU 轻量实验和项目，比较输入表示、参数学习、预测结果与运行开销。

多模态是重点，思想迁移是特色：比较传统信号变换与可学习表示、时空对应与语义匹配、条件预测与语言生成。例如，降低图像分辨率后，检查哪些细节丢失、描述怎样变化，以及计算开销是否减少。

## 从哪里开始

| 目标 | 建议入口 |
|---|---|
| 阅读教程 | 初次阅读先看[如何使用本教程](/00_introduction/05_how_to_use_this_tutorial)，再按[学习路径](/00_introduction/02_learning_paths)选择起点 |
| 运行第一个实验 | 见下方[运行第一个实验](#运行第一个实验)；更多脚本见[代码运行指南](/appendix/C_code_guide) |
| 选择综合项目 | 查看[项目实践](#项目实践)，比较方法、指标与错误案例 |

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

`make test` 会先同步文档图片；未安装可选依赖时，对应测试显示为跳过，例如图论演示的 `networkx` 测试。

可选练习：在 `build_synthetic_sequence` 函数的 `return x` 前加上 `x[0, 0, 1] += 1.0`，重新运行，观察第一个位置的权重和输出变化。完整 Quickstart 见[根目录 README](https://github.com/datawhalechina/signal-to-intelligence/blob/main/README.md#本地运行)，其他环境见[环境配置](/appendix/B_environment_setup)。

## 学习主线

![从信号处理到智能系统的教程主线](/diagrams/tutorial-roadmap.svg)

*章节主图：按上排从左到右、下排从右到左阅读。第 1—4 章比较信号变换、参数学习与序列聚合，第 5—8 章继续学习语言模型训练、应用、多模态与部署。虚线表示根据评估错误回查数据和模型配置。*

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

已有项目覆盖以下内容，运行前先阅读对应项目的条件和步骤：

| 项目 | 实践内容 | 默认入口与额外条件 |
|---|---|---|
| [信号检测](../projects/signal_detection/README.md) | 检测方法、噪声与误报漏报 | 默认 CPU 离线 |
| [视觉检测](../projects/vision_detection_comparison/README.md) | YOLO/DETR 的质量与延迟 | 需权重、标注图片与额外依赖 |
| [空间感知](../projects/spatial_perception/README.md) | 合成相机的位姿、三角化与深度误差 | 默认 CPU 离线 |
| [图文检索与生成](../projects/image_text_retrieval/README.md) | 图文匹配、视觉条件生成与质量—资源对照 | 默认 CPU 离线基线；真实模型需数据、权重及对应环境 |
| [音频事件](../projects/audio_event_detection/README.md) | 时频表示、事件识别与文本匹配 | 默认 CPU 离线基线；公开录音与 CLAP 需额外准备 |

图文项目已提供 [Qwen视觉接口与三档预算记录](../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md)，评价采用[自动检查为主、人工可选抽查](../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)。程序与匹配评分不代替逐条事实验证，已测范围与未验证内容在结果页分别记录。

音频项目已提供 ESC-10 四类录音的[真实数据结果](../projects/audio_event_detection/REAL_AUDIO_RESULTS.md)，包含训练、验证与测试划分。

## 理论、实验与项目的关系

| 目录 | 职责 |
| --- | --- |
| `docs/` | 阅读概念、公式、例子与实验结果分析 |
| `code/` | 保存按章节组织的算法实验和可复用实现 |
| `projects/` | 组织基线、对照、评估、失败分析和报告 |
| `notebooks/` | 用于交互式讲解和参数探索，不复制核心算法 |
| `tests/` | 验证核心行为、项目结构和文档约束 |

章节最低实践复用 `code/` 脚本；项目在此基础上组织多种方法、数据与错误分析。项目规划见[章节项目说明](../projects/README.md)。

## 附录入口

- [附录 A：数学与符号参考](/appendix/A_math_reference)
- [附录 B：环境配置](/appendix/B_environment_setup)
- [附录 C：代码运行指南](/appendix/C_code_guide)
- [附录 D：数学前置导航](/appendix/D_math_quick_reference)
- [附录 E：项目维护说明](/appendix/E_project_maintenance)
- [附录 F：图像与可视化规范](/appendix/F_visual_guide)
- [附录 G：术语表](/appendix/G_glossary)
