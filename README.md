# 从信号到智能：写给工程师的大模型教程

`signal-to-intelligence` | 从信号表示、参数学习到语言生成与多模态应用

[📖 **在线文档：** https://datawhalechina.github.io/signal-to-intelligence/](https://datawhalechina.github.io/signal-to-intelligence/)
[🔗 **GitHub 仓库：** https://github.com/datawhalechina/signal-to-intelligence](https://github.com/datawhalechina/signal-to-intelligence)

本教程面向有信号处理、通信或控制背景的工程师，连接DSP、统计、优化、深度学习、Transformer、LLM和多模态，学习输入表示、参数更新与预测生成。

多模态是重点，思想迁移是特色：用已有的变换、估计和条件预测知识理解可学习表示与语言模型。每章结合机制讲解和CPU轻量实验，项目进一步比较任务效果与运行开销。

## 如何开始

阅读正文不需要配置本地环境。按当前目标选择入口：

| 目标 | 入口 |
|---|---|
| 阅读教程 | [在线文档](https://datawhalechina.github.io/signal-to-intelligence/)；初次阅读先看[如何使用本教程](docs/00_introduction/05_how_to_use_this_tutorial.md) |
| 运行第一个实验 | [本地运行](#本地运行) |
| 选择项目实践 | [项目实践](#项目实践)，按任务选择项目 |

按已有基础选择起点，见[学习路径](docs/00_introduction/02_learning_paths.md)。

同一实验已有 Notebook 时，可按[Notebook指南](notebooks/README.md)选择交互方式；阅读与实践的配合见[使用指南](docs/00_introduction/05_how_to_use_this_tutorial.md#按什么顺序阅读和实践)。

## 本地运行

Quickstart 使用 **Python 3.10 或更高版本**，以下命令适用于 Linux、macOS 或 WSL2。安装依赖需要网络；安装后，默认测试和本例使用 CPU 与本地数据。其他环境见[环境配置](docs/appendix/B_environment_setup.md)。

```bash
git clone https://github.com/datawhalechina/signal-to-intelligence.git
cd signal-to-intelligence

# Linux / macOS / WSL2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# 运行一个章节实验：自注意力与图表生成
make run-exp-ch04

# 检查代码与文档入口
make test
```

运行后应看到：

- 终端输出序列长度、各头权重统计，以及 `(8, 32)` 的输出形状；
- 生成图表 [`assets/ch04_self_attention.png`](assets/ch04_self_attention.png)，包括平均注意力、部分头的权重和权重分布；
- 测试完成后显示通过结果。

`make test` 会先同步文档图片；未安装可选依赖时，相关测试显示为跳过。

这个实验使用合成输入与预设投影，展示前向计算，不训练模型。

可选练习：[改变输入，比较注意力权重与输出](docs/04_transformer/README.md#最低实践任务)。

其他章节命令见 `make help`，依赖说明见[代码运行指南](docs/appendix/C_code_guide.md)。

## 学习主线

<img src="docs/public/diagrams/readme-thought-transfer.svg" alt="从信号表示、时空对应与历史预测，比较可学习表示、跨模态匹配与语言生成" width="640">

三行虚线分别对照表示、对应关系与预测任务。完整联系见[跨章节概念对应图](docs/00_introduction/03_overview.md#四条跨章节连接)。

<picture>
  <source media="(max-width: 640px)" srcset="docs/public/diagrams/tutorial-roadmap-mobile.svg">
  <img src="docs/public/diagrams/tutorial-roadmap.svg" alt="从信号表示到智能系统部署的八章学习主线">
</picture>

桌面图按上排从左到右、下排从右到左阅读；窄屏版本按从上到下阅读。虚线表示根据评估中的错误，回查数据、表示与模型配置。

## 章节导航

| 章节 | 核心问题 |
|------|----------|
| [第 0 章：导论](docs/00_introduction/README.md) | 按已有基础从哪里开始，正文、代码和项目怎样配合？ |
| [第 1 章：DSP 基础](docs/01_dsp/README.md) | 怎样分析频率、滤除噪声、检测信号和估计参数？ |
| [第 2 章：优化与机器学习](docs/02_optimization/README.md) | 怎样定义预测误差、更新参数并检查测试结果？ |
| [第 3 章：深度学习快速通道](docs/03_deep_learning_fast/README.md) | 卷积核怎样从数据中学习，递推状态怎样保留历史？ |
| [第 4 章：Transformer](docs/04_transformer/README.md) | Q/K/V 怎样计算聚合结果，位置与掩码怎样影响输出？ |
| [第 5 章：LLM 基础](docs/05_llm_basics/README.md) | 怎样用下一 token 目标训练模型，再逐步生成文本？ |
| [第 6 章：LLM 应用](docs/06_llm_applications/README.md) | 何时修改提示、微调参数、检索资料或调用工具？ |
| [第 7 章：多模态 LLM](docs/07_multimodal_llm/README.md) | 图像、音频怎样匹配文本，模态表示怎样用于语言生成？ |
| [第 8 章：工程实践与部署](docs/08_llm_engineering/README.md) | 怎样压缩模型、测量内存与延迟，并处理运行失败？ |

需要补充数学知识时，查阅[数学前置导航](docs/appendix/D_math_quick_reference.md)。

## 项目实践

按任务选择项目，比较基线、指标与错误案例：

| 项目 | 比较什么 | 默认入口与额外条件 |
|---|---|---|
| [信号检测](projects/signal_detection/README.md) | 检测方法、噪声与误报漏报 | 默认 CPU 离线 |
| [视觉检测](projects/vision_detection_comparison/README.md) | YOLO 与 DETR 的检测结果和延迟 | 需模型权重、标注图片与额外依赖 |
| [空间感知](projects/spatial_perception/README.md) | 合成相机下的位姿、三角化与深度误差 | 默认 CPU 离线 |
| [日志分类](projects/prompt_comparison/README.md) | 零样本、示例提示与LoRA更新的分类结果 | 默认离线回看记录；真实推理与训练需权重及额外依赖 |
| [图文检索与生成](projects/image_text_retrieval/README.md) | 图文匹配、视觉条件生成与质量—资源对照 | 默认 CPU 离线基线；真实模型需数据、权重及对应环境 |
| [音频事件](projects/audio_event_detection/README.md) | 时频表示、事件识别与文本匹配 | 默认 CPU 离线基线；公开录音与 CLAP 需额外准备 |

项目步骤、结果及验证范围见各项目README，完整路线见[项目说明](projects/README.md)。

## 仓库结构与贡献

```text
docs/       教程正文、章节首页、专题与附录
code/       与章节对应的可运行实验
notebooks/  面向交互学习的 Notebook，复用 code/ 中的实现
projects/   跨知识点的综合项目与分阶段扩展
tests/      代码行为、文档入口和项目元数据测试
deploy/     CPU / GPU Docker 环境配置
```

欢迎通过 [Issue](https://github.com/datawhalechina/signal-to-intelligence/issues) 报告概念、公式、代码或文档问题。贡献方式、维护者与站点预览步骤见[项目维护说明](docs/appendix/E_project_maintenance.md)。

**版本：** v3.2

---

## LICENSE

<a rel="license" href="https://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="CC BY-NC-SA 4.0" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />
本项目采用 **知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议（CC BY-NC-SA 4.0）**。

- 使用本项目内容时请保留署名并注明来源。
- 不得用于商业用途。
- 如对内容进行再创作或再发布，请保持相同许可。

具体条款可参考 [Creative Commons 官方说明](https://creativecommons.org/licenses/by-nc-sa/4.0/)。如需商用授权或其他许可安排，请联系仓库维护者。
