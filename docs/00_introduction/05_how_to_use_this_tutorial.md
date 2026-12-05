# 如何使用本教程

先用正文理解概念，再选择章节指定的脚本、项目基础流程或 Notebook 观察计算结果；需要更多数据和模型对照时，继续项目中的扩展实验。

| 入口 | 用途 | 位置 |
|------|------|----------|
| 在线文档 | 阅读概念、公式、例子和结果分析 | `docs/` |
| Python 脚本与测试 | 复现实验、修改参数、验证行为 | `code/`、`tests/` |
| Notebook | 交互运行和课堂演示 | `notebooks/`，核心逻辑复用 `code/` |
| 项目 | 组织数据、对照、指标、失败案例和结论 | `projects/` |

## 按什么顺序阅读和实践

正文解释方法怎样工作，并给出公式、例子和轻量实验。需要进一步推导或实现细节时，再阅读扩展文章。

遇到跨章节术语时，先查[附录 G：术语表](../appendix/G_glossary.md)；需要核对符号和公式时查[附录 A：数学与符号参考](../appendix/A_math_reference.md)；需要判断某章的数学前置时查[附录 D：数学前置导航](../appendix/D_math_quick_reference.md)。

每章的建议顺序是：

![从正文到章节实践，再到项目扩展的学习路径](/diagrams/tutorial-reading-practice.svg)

*图 0.5-1：先读正文，再用脚本、项目基础流程或 Notebook 完成章节实践；按需要继续项目中的扩展实验。虚线表示遇到问题时回查概念和前置知识。*

最低实践复用已有脚本或项目基础流程，按章首页完成参数修改或固定配置对照。希望进一步比较数据、模型和错误案例时，再进入项目中的扩展实验。

同一实验已有 Notebook 时可选择交互入口，并非各章所有脚本都有对应单元；实际覆盖见 [Notebook 指南](../../notebooks/README.md)。也可查看[阅读与实践简图](../public/diagrams/readme-practice-path.svg)。

## 各章实验需要什么环境

| 章节 | 默认实验 | 可选依赖 |
|------|----------|----------|
| 第1—4章 | NumPy、SciPy、Matplotlib 等离线实验 | 深度学习框架用于部分模型示例 |
| 第5章 | Token、预训练和生成机制的离线实验 | API 或本地模型 |
| 第6章 | Prompt、微调、RAG、Agent 的轻量模拟 | 真实模型、向量数据库 |
| 第7章 | 视觉与非视觉信号表示、模态对齐的轻量实验 | 真实多模态权重与 GPU |
| 第8章 | 成本、推理和可靠性分析 | 真实部署环境 |

准确的脚本清单和依赖见[代码运行指南](../appendix/C_code_guide.md)。

## 本地运行

```bash
pip install -e .
make test
make run-exp-ch04
```

需要 API、GPU 或额外模型的实验不会放进默认离线验证。环境配置见[附录 B](../appendix/B_environment_setup.md)。

## Notebook

Notebook 支持逐步执行和调参。每章对应一个交互入口：

| 章节 | Notebook | Colab |
|------|----------|-------|
| 第1章 | `ch01_dsp_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch01_dsp_interactive.ipynb) |
| 第2章 | `ch02_optimization_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch02_optimization_interactive.ipynb) |
| 第3章 | `ch03_deep_learning_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch03_deep_learning_interactive.ipynb) |
| 第4章 | `ch04_transformer_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch04_transformer_interactive.ipynb) |
| 第5章 | `ch05_llm_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch05_llm_interactive.ipynb) |
| 第6章 | `ch06_llm_applications_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch06_llm_applications_interactive.ipynb) |
| 第7章 | `ch07_multimodal_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch07_multimodal_interactive.ipynb) |
| 第8章 | `ch08_engineering_interactive.ipynb` | [打开](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch08_engineering_interactive.ipynb) |

本地先在仓库根目录安装 `python -m pip install -e '.[notebook]'`，再运行 `python -m jupyter notebook`。各入口实际包含的实验及其边界见 [Notebook 指南](../../notebooks/README.md)。Notebook 通过 `notebooks/bootstrap.py` 导出的加载函数复用仓库代码。

Colab 链接只打开 Notebook，不会自动准备仓库。先在 Colab 新建单元格，执行以下准备步骤，再从正文第一个单元格开始运行：

```python
from pathlib import Path
import os
import subprocess
import sys

root = Path("/content/signal-to-intelligence")
if not root.exists():
    subprocess.run(["git", "clone", "https://github.com/datawhalechina/signal-to-intelligence.git", str(root)], check=True)
os.chdir(root)
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[notebook]"], check=True)
```

这一步需要网络；后续默认章节实验使用本地代码，不调用模型 API。

## 项目

项目练习包括问题定义、数据准备、基线比较、指标计算和错误分析。运行前阅读项目 README，运行后到 `outputs/` 查看生成的图表与结果。目录通常包含：

```text
projects/<project-name>/
├── README.md
├── main.py
├── experiment.py       # 按需
├── evaluate.py         # 按需
└── outputs/            # 本地生成，不提交
```

详细要求见[项目说明](../../projects/README.md)。

## 参与贡献

提交文档、图片、代码或 Notebook 修改前，阅读[项目维护说明](../appendix/E_project_maintenance.md)中的编辑与验证约定。
