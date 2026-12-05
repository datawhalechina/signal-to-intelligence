# Notebook 使用指南

Notebook 用来调整参数、观察图表，算法实现在 `code/` 中。默认实验使用 CPU 和本地数据。

## 安装并启动

在仓库根目录运行：

```bash
python -m pip install -e '.[notebook]'
python -m jupyter notebook
```

进入 `notebooks/`，打开对应章节，从第一个单元格顺序执行。也可以在 `notebooks/` 目录启动 Jupyter；初始化单元格会查找仓库根目录。Colab 用户需要先自行克隆仓库并切换到仓库目录。

滑块需要运行中的内核和 ipywidgets 支持。静态预览不能重新计算。

## 每份 Notebook 实际包含什么

| 章节 | 文件 | 已提供的实验与边界 |
| --- | --- | --- |
| 1：DSP | [ch01_dsp_interactive.ipynb](ch01_dsp_interactive.ipynb) | 双频信号的 FFT 滑块、正弦位置编码 |
| 2：优化 | [ch02_optimization_interactive.ipynb](ch02_optimization_interactive.ipynb) | 梯度下降滑块、完整训练／验证／测试流程、LMS/Adam 对照 |
| 3：深度学习 | [ch03_deep_learning_interactive.ipynb](ch03_deep_learning_interactive.ipynb) | 卷积滑块、同一正弦数据上的 MLP 预算与均值基线、合成条纹 CNN 训练前后表示；滑块本身不训练模型 |
| 4：Transformer | [ch04_transformer_interactive.ipynb](ch04_transformer_interactive.ipynb) | 缩放点积注意力；复用简化模型核对隐藏表示、词表概率与损失，不训练完整 Transformer |
| 5：LLM | [ch05_llm_interactive.ipynb](ch05_llm_interactive.ipynb) | 微型模型训练与生成，逐参数核对一次单句更新；幂律仅为公式示意 |
| 6：应用 | [ch06_llm_applications_interactive.ipynb](ch06_llm_applications_interactive.ipynb) | 本地文档检索与提示拼接；不调用 LLM，也不运行 Agent |
| 7：多模态 | [ch07_multimodal_interactive.ipynb](ch07_multimodal_interactive.ipynb) | 随机向量示意与实际 64 参数投影训练，分开说明；不训练或调用 CLIP |
| 8：工程 | [ch08_engineering_interactive.ipynb](ch08_engineering_interactive.ipynb) | 教学价格下的费用估算与同一检索任务的量化载荷／质量对照；不是 LLM 硬件性能测试 |

继续学习时，可按各章文档选择 `code/` 实验或 [projects/](../projects/README.md) 中的项目。

第 6 章 Notebook 对应 RAG 检索与提示拼接选读；章首页的最低任务使用日志提示对照或只读工作流脚本。第 7 章 Notebook 覆盖随机向量演示与可选投影训练；章首页的图像/音频最低任务仍按[章节说明](../docs/07_multimodal_llm/README.md#最低实践任务)选择。按表中的实际覆盖切换入口，不要求把同一章节的所有实验都完成。

第 5 章的 GRPO 算例目前只在 [`grpo_math.py`](../code/ch05_llm_basics/grpo_math.py) 中计算固定候选的优势与目标，不采样或训练模型。真实日志 LoRA 与 CPU 测量在[日志项目](../projects/prompt_comparison/README.md)中，默认命令读取已有报告，显式训练需准备模型。它们尚未加入第 5、6 章 Notebook；上表列出的是 Notebook 本身已提供的实验。

## 如何做一次有效的参数实验

第7章的Qwen单图视觉接口、三档GPU预算及自动评价目前只在图文项目脚本中提供，未加入交互Notebook。Notebook仍用于可控表示与投影训练；新实验的保存结果可按 [代码指南](../docs/appendix/C_code_guide.md#qwen-generation-budget)回看，不要求为了完成Notebook下载真实权重或运行GPU。

1. 从头运行并记录默认参数和结果。
2. 固定随机种子，每次只改一个参数。
3. 同时记录预期与实际变化，并区分公式演示、前向计算和模型训练。
4. 对照章节解释结果；没有出现预期现象时，先检查输入、随机性和实验边界。

## 维护与验证

Notebook 通过 `notebooks/bootstrap.py` 导出的 `load_code_module` 加载脚本。维护时优先修改 `code/`，Notebook 负责参数设置、可视化和说明。

```bash
# 从仓库根目录验证；执行结果另存，避免覆盖源文件。
python -m nbconvert --execute --to notebook \
  --ExecutePreprocessor.timeout=180 \
  --output-dir=/tmp/tutorial-notebooks notebooks/ch08_engineering_interactive.ipynb
```

提交前从头执行，检查图表标题、坐标、输出和说明是否一致。环境问题参见 [附录 B](../docs/appendix/B_cloud_deployment.md)。
