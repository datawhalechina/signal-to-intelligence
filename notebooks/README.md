# Notebook 使用指南

默认实验用 CPU 和本地数据。想改变参数并立即看图，从下表选实验。

## 安装并启动

在仓库根目录运行：

```bash
python -m pip install -e '.[notebook]'
python -m jupyter notebook
```

进入 `notebooks/`，打开对应章节，从第一个单元格顺序执行。也可在 `notebooks/` 目录启动 Jupyter，初始化单元格会查找仓库根目录。用 Colab 时，先走[云端准备步骤](../docs/appendix/B_environment_setup.md#colab-notebook-setup)。

滑块需要运行中的内核和 ipywidgets 支持。静态预览不能重新计算。

## 每份 Notebook 实际包含什么

| 章节 | Notebook | 可以练什么 | 动手入口 |
|---|---|---|---|
| 1：DSP | [文件](ch01_dsp_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch01_dsp_interactive.ipynb) | 双频 FFT 滑块、正弦位置编码 | 可用 FFT 滑块完成：只改第二个音调，查哪条谱峰移动 |
| 2：优化 | [文件](ch02_optimization_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch02_optimization_interactive.ipynb) | 梯度下降、训练／验证／测试、LMS 与 Adam | 可检查学习率选型；需保存正式报告时执行[章首页命令](../docs/02_optimization/README.md#最低实践任务) |
| 3：深度学习 | [文件](ch03_deep_learning_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch03_deep_learning_interactive.ipynb) | 卷积前向、MLP 的无噪参考误差、条纹 CNN 训练前后 | 可用训练前后单元完成；要保存 JSON 和数组时用[章首页命令](../docs/03_deep_learning_fast/README.md#最低实践任务) |
| 4：Transformer | [文件](ch04_transformer_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch04_transformer_interactive.ipynb) | 缩放点积注意力；借用尚未训练的 `TinyAttentionLM` 查看隐藏表示和词表概率，只做前向计算 | 把[4.1 的三位置代码](../docs/04_transformer/01_attention.md#three-position-aggregation)贴进单元格，核对掩码对照 |
| 5：LLM | [文件](ch05_llm_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch05_llm_interactive.ipynb) | 在六句人工语料上训练 `TinyAttentionLM` 并跟踪生成，另做一次单句更新；幂律为公式示意 | 训练和生成可在页内观察；要按字段核对保存记录，用[章首页命令](../docs/05_llm_basics/README.md#最低实践任务) |
| 6：应用 | [文件](ch06_llm_applications_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch06_llm_applications_interactive.ipynb) | 本地检索与提示拼接，不调用 LLM 或 Agent | [章首页任务](../docs/06_llm_applications/README.md#最低实践任务)使用日志回放或只读工具脚本 |
| 7：多模态 | [文件](ch07_multimodal_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch07_multimodal_interactive.ipynb) | 随机向量演示、64 参数投影训练，不加载 CLIP | 用[章首页路线](../docs/07_multimodal_llm/README.md#最低实践任务)做检索、音频匹配或描述回放；[真实生成结果](../docs/appendix/C_code_guide.md#qwen-generation-budget)用脚本回放 |
| 8：工程 | [文件](ch08_engineering_interactive.ipynb) · [Colab](https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/ch08_engineering_interactive.ipynb) | 费用估算、检索量化的载荷与质量对照 | 到[章首页](../docs/08_llm_engineering/README.md#最低实践任务)回放日志分类的实测计时 |

## 如何做一次有效的参数实验

以第 1 章为例：记下双频 FFT 图上的两个峰，只把第二个音调从 10 Hz 改到 15 Hz，噪声滑块保持原值。说清哪条峰移动了。如果两张图同时改了频率和噪声，就先恢复一个参数再比。

## 维护与验证

修改或提交 Notebook 时，按[维护规则](../docs/appendix/E_project_maintenance.md#notebook-维护规则)验证，执行结果另存。
