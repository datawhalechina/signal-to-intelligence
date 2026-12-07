# 如何使用本教程

## 按什么顺序阅读和实践

![读正文并选一项练习，运行或复算，再解释结果](../public/diagrams/tutorial-reading-practice.svg)

做对照时，记下改了什么、保持了什么，再看结果如何变化。

查阅：[术语表](../appendix/G_glossary.md) · [数学与符号参考](../appendix/A_math_reference.md)（含[各章数学前置](../appendix/A_math_reference.md#各章需要哪些数学基础)）

## 选脚本、Notebook 或项目

<span id="本地运行"></span>

第一次运行，先用 [Quickstart](../../README.md#本地运行)检查环境。

- **脚本：** 复现实验或改变一个参数做对照，按[代码运行指南](../appendix/C_code_guide.md)找命令。
- <span id="notebook"></span>**Notebook：** 想分步查看计算或画图，按 [Notebook 指南](../../notebooks/README.md)选实验。使用 Colab 时，先看[环境准备](../appendix/B_environment_setup.md#colab-notebook-setup)。
- <span id="项目"></span>**项目：** 想比较多种方法或分析错例，从[项目索引](../../projects/README.md)选一个任务。

<span id="运行条件"></span>
<span id="各章实验需要什么环境"></span>
<span id="模型架构与工具链选择"></span>
<span id="各章实验需要哪些运行条件"></span>
<span id="工具链选择决策表"></span>
<span id="按运行方式准备数据、依赖和权限"></span>
<span id="按输出任务预览模型结构"></span>
<span id="模型选择检查表"></span>

## 运行条件（按需查）

| 运行方式 | 运行前准备什么 | 配置入口 |
|---|---|---|
| 离线教学实验或复算已有结果 | Python 依赖、仓库里的数据或记录 | [环境配置](../appendix/B_environment_setup.md) |
| 在本机加载真实权重 | 实验指定的模型版本、处理器、数据、存储与设备 | [模型获取](../appendix/B_model_sources.md) · [本地推理](../appendix/B_local_inference.md) |
| 调用模型服务 | 模型 ID、接口地址、凭据，以及发送数据的许可 | [API 配置](../appendix/B_api_configuration.md) |
| 在远程机器或容器中运行 | 代码版本、依赖、数据与权重的挂载位置、设备权限 | [远程环境](../appendix/B_environment_setup.md#colab-notebook-setup) · [容器环境](../../deploy/README.md) |

<a id="参与贡献" name="参与贡献"></a>
