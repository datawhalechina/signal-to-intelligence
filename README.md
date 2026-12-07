# 从信号到智能：写给工程师的大模型教程

[阅读在线教程](https://datawhalechina.github.io/signal-to-intelligence/) · [本地运行](#本地运行)

面向有信号处理、通信、控制等背景的工程师和学生。教程从熟悉的工程问题讲起，用对照实验说明信号处理的思路怎样用到大模型上，重点看多模态任务。

![从信号表示与预测出发，理解大模型的特征学习与生成，再走向图像、音频与文字的多模态处理](docs/public/diagrams/readme-theme.svg)

<a id="学习主线" name="学习主线"></a>
<a id="章节导航" name="章节导航"></a>

## 如何开始

第一次读，可以从[第 1 章的频谱练习](docs/01_dsp/README.md#最低实践任务)入手，沿第 1–5 章学到语言模型。已有基础可[按目标跳读](docs/00_introduction/02_learning_plan.md#按目标选择)：做文本应用读第 6 章，做多模态读第 7 章；需要测量和部署时，再读第 8 章。

| 章节 | 核心问题 |
|------|----------|
| [第 0 章：导论](docs/00_introduction/README.md) | 按已有基础从哪里开始，正文、代码和项目怎样配合？ |
| [第 1 章：DSP 基础](docs/01_dsp/README.md) | 怎样分析频率、滤除噪声、检测信号和估计参数？ |
| [第 2 章：优化与机器学习](docs/02_optimization/README.md) | 怎样定义预测误差、更新参数并检查测试结果？ |
| [第 3 章：深度学习快速通道](docs/03_deep_learning_fast/README.md) | 卷积核怎样从数据中学习，递推状态怎样保留历史？ |
| [第 4 章：Transformer](docs/04_transformer/README.md) | 序列中的每个位置怎样从其他位置取信息？ |
| [第 5 章：LLM 基础](docs/05_llm_basics/README.md) | 怎样训练模型预测下一个词元，再用它逐步生成文本？ |
| [第 6 章：LLM 应用](docs/06_llm_applications/README.md) | 何时修改提示、微调参数、检索资料或调用工具？ |
| [第 7 章：多模态 LLM](docs/07_multimodal_llm/README.md) | 怎样让图像、音频与文字匹配？模型又怎样利用图像回答问题？ |
| [第 8 章：工程实践与部署](docs/08_llm_engineering/README.md) | 同一任务下，换一套配置后，结果是否仍然达标，耗时和内存占用变了多少？ |

参考：[术语表](docs/appendix/G_glossary.md) · [数学前置](docs/appendix/A_math_reference.md#各章需要哪些数学基础)

<a id="本地运行" name="本地运行"></a>

## 本地运行与练习

在 Linux、macOS 或 WSL2 下使用 **Python 3.10 或更新版本**，联网安装依赖。安装后，用第 4 章的自注意力例子验证运行环境：只用 CPU，无需下载模型或数据。其他环境见[环境配置](docs/appendix/B_environment_setup.md)。

已有本地仓库时，在仓库根目录从 `python3 -m venv .venv` 开始。

```bash
git clone https://github.com/datawhalechina/signal-to-intelligence.git
cd signal-to-intelligence

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python code/ch04_transformer/self_attention.py --output data/generated/quickstart/self_attention.png
```

跑通后，终端显示输出形状 `(8, 32)`，图保存到 `data/generated/quickstart/self_attention.png`。

<a id="按任务学习" name="按任务学习"></a>
<a id="项目实践" name="项目实践"></a>
<a id="动手练习" name="动手练习"></a>

接下来可按 [Task 0–6 学习计划](docs/00_introduction/02_learning_plan.md#task-0)逐章练习，或从[项目索引](projects/README.md)选一个任务。

[代码运行指南](docs/appendix/C_code_guide.md) · [Notebook](notebooks/README.md)

<a id="仓库结构与贡献" name="仓库结构与贡献"></a>

## 贡献

发现概念、公式或代码问题，欢迎提 [Issue](https://github.com/datawhalechina/signal-to-intelligence/issues)。准备修改时，请查[项目维护说明](docs/appendix/E_project_maintenance.md)中的贡献流程和测试命令。

---

## LICENSE

本项目采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可。如需另行授权，请联系项目维护者。
