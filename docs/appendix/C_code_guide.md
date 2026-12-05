# 代码运行指南

本指南是各章代码实验的依赖参考手册。环境配置和安装步骤见 [附录B](B_environment_setup.md)。

---

## 目录

1. [快速命令](#快速命令)
2. [目录职责与项目入口](#目录职责与项目入口)
3. [依赖总览](#依赖总览)
4. [代码实验清单](#代码实验清单)
5. [常见问题](#常见问题)

---

## 快速命令

```bash
# 运行任意实验
python code/ch{N}_{topic}/{script}.py

# 运行所有测试（隔离本机全局 pytest 插件）
make test

# 生成覆盖率报告
make test-cov

# 按章节运行（使用 Makefile）
make run-exp-ch01   # 离线，<5s
make run-exp-ch05   # 离线（9个脚本）
make run-exp-ch05-api  # 需要 llama.cpp / Ollama 或 API Key
make run-exp-ch08   # 离线，运行第8章 4 个模拟/估算脚本
make test
```

## 常用 Make 命令

| 命令 | 作用 |
|------|------|
| `make install` | 安装核心 Python 依赖，等价于 `pip install -e .` |
| `make install-ml` | 安装深度学习依赖 |
| `make install-llm` | 安装 LLM API 依赖 |
| `make install-rag` | 安装 RAG 依赖 |
| `make install-hf` | 安装 Hugging Face 生态依赖 |
| `make test` | 运行全部测试 |
| `make test-cov` | 运行测试并生成覆盖率报告 |
| `make lint-ch04` | 检查第 4 章代码结构试点与对应测试 |
| `make run-exp-ch01` | 运行第 1 章主要离线实验 |
| `make run-exp-ch02` | 运行第 2 章主要离线实验 |
| `make run-exp-ch03` | 运行第 3 章主要离线实验 |
| `make run-exp-ch04` | 运行第 4 章主要离线实验 |
| `make run-exp-ch05` | 运行第 5 章离线实验 |
| `make run-exp-ch06` | 运行第 6 章 Prompt、微调、RAG、Agent 与系统选型实验 |
| `make run-exp-ch07` | 运行第 7 章轻量多模态实验 |
| `make run-exp-ch08` | 运行第 8 章工程实践演示 |
| `make run-all-exp` | 运行所有默认离线实验 |
| `make clean` | 删除 Python 构建产物和缓存 |
| `make clean-cache` | 删除测试、类型检查和覆盖率缓存 |
| `make docker-check` | 解析 CPU/GPU Compose，不启动服务 |
| `make docker-up` | 联网构建 CPU 镜像并启动本机认证 Notebook |
| `make docker-up-gpu` | 按需构建 GPU 镜像并启动；先核对驱动和基础镜像 |
| `make docker-down` | 停止两套教程服务，保留挂载输出；详情见 [容器说明](../../deploy/README.md) |

命令实现以仓库 Makefile 为准，`make help` 查看完整目标。不使用 Make 时，可运行下方实验清单中的 Python 命令。安装与环境准备见[环境配置](B_environment_setup.md)，贡献与测试约定见[维护说明](E_project_maintenance.md)。


## 目录职责与项目入口

```text
code/       单点算法实验和图表生成，是核心实现源头
tests/      验证 code/ 中函数和实验行为
notebooks/  交互式参数探索和可视化
projects/   章节项目、对照实验、评估和综合实践
assets/     实验生成的图片
```

最低实践任务复用 `code/` 脚本或已有项目的基础入口，以章首页交付物为准，不需要为每个任务新建文件。需要多个实验、指标、失败分析或完整报告时，再按 [`projects/README.md`](../../projects/README.md) 组织或扩展项目目录。

项目从仓库根目录运行。包含相对导入的项目使用模块入口，例如：

```bash
python -m projects.image_text_retrieval.main
python -m projects.audio_event_detection.main
```

项目生成物放在项目自己的 `outputs/` 目录；该目录默认不提交。算法实现发生变化时，优先修改 `code/`，项目只维护编排和评估逻辑。

---

## 🎯 快速判断：我能运行什么？

根据你的资源和需求，查看能运行哪些脚本：

### 场景 1️⃣：只有 CPU、完全离线

✅ **能运行：** 第 1-6 章默认实验、第 6 章扩展实验、第 7 章默认离线实验、第 8 章实验
❌ **不能运行：** 第 7 章重度脚本（需要下载模型权重）

```bash
pip install -e .
make run-exp-ch01 run-exp-ch02 run-exp-ch03 run-exp-ch04
make run-exp-ch05 run-exp-ch06 run-exp-ch07 run-exp-ch08
```

### 场景 2️⃣：有国内 API（DeepSeek / 阿里云） 或 本地 llama.cpp / Ollama

✅ **额外能运行：** 第 5 章的 `llm_api_demo.py`  
**依赖：** `pip install -e ".[llm]"` + 设置 API Key 或启动 llama.cpp / Ollama 本地服务

```bash
export DEEPSEEK_API_KEY="your-key"
python code/ch05_llm_basics/llm_api_demo.py
```

### 场景 3️⃣：有 GPU + 能下载模型权重

✅ **额外能运行：** 第 7 章真实 CLIP 对齐演示
**依赖：** `pip install -e ".[hf]"` 和 `pip install openai-clip`

```bash
pip install -e ".[hf]"
pip install openai-clip
make run-exp-ch07-heavy
```

### 场景 4️⃣：使用 Google Colab

Colab 可运行各章 Notebook，但可用 CPU/GPU、会话时长和预装依赖由当前运行时决定。Notebook 会复用仓库 `code/`，需要额外模型或 GPU 的单元仍应按页面说明安装依赖并检查资源。当前没有经过维护者验证的 CNB 一键入口。

---

## 依赖总览

各章代码实验所需依赖一览。核心依赖（numpy / matplotlib / scipy / pytest）通过 `pip install -e .` 安装；可选依赖按章节按需安装。

| 章节 | 核心依赖 | 可选依赖 | API / 外部资源 |
|------|---------|---------|--------------|
| 第1章 DSP | numpy, matplotlib, scipy | — | — |
| 第2章 优化 | numpy, matplotlib | — | — |
| 第3章 深度学习 | numpy, matplotlib | — | — |
| 第4章 Transformer | numpy, matplotlib | networkx¹ | — |
| 第5章 LLM基础 | numpy, matplotlib, scipy | openai, anthropic² | llama.cpp / Ollama（本地）或任一 API Key |
| 第6章 LLM应用 | numpy, matplotlib | langchain, faiss-cpu³ | — |
| 第7章 多模态 | numpy, matplotlib | torch, Pillow, seaborn, openai-clip⁴ | `clip_alignment_demo.py` 首次运行下载 CLIP 权重⁵ |
| 第8章 工程实践 | numpy | — | — |

**注释：**
1. `networkx` 仅 `ch04_transformer/graph_theory_demo.py` 使用，不在 `make run-exp-ch04` 中：`pip install networkx`
2. 可选；`llm_api_demo.py` 优先检测本地 llama.cpp / Ollama 兼容服务，无需 API Key 也可运行
3. `make run-exp-ch06` 运行 Prompt、微调、RAG、Agent 与系统选型的轻量模拟，无需安装 langchain/faiss
4. 仅 `ch07_multimodal_llm/` 中的重度脚本（`make run-exp-ch07-heavy`），先执行 `pip install -e ".[hf]"`
5. `clip_alignment_demo.py` 还需 `pip install openai-clip`；权重大小和缓存位置以当前模型仓库为准。

模型/API 和数据集的统一登记见 `configs/models.yaml` 与 `configs/datasets.yaml`。章节文档、代码注释和 Notebook 涉及外部模型或数据集时，应以这两个文件为事实来源，避免在多个文档中维护互相冲突的版本、依赖和下载说明。

---

## 代码实验清单

### 第1章：DSP基础

> ⭐ **完全离线** — 仅需 numpy, matplotlib, scipy，无需任何 API 或模型

#### 主力脚本（`make run-exp-ch01`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `fft_spectrum.py` | FFT 频谱分析，正弦信号分解 | `assets/ch01_fft_spectrum.png` | <1s |
| `positional_encoding.py` | Transformer 位置编码可视化 | `assets/ch01_positional_encoding.png` | <1s |

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `signal_three_views.py` | 信号的时域/频域/相位三视角 | scipy | `ch01_three_views.png` |
| `signal_dimensions.py` | 信号维度与表示 | — | `ch01_signal_dimensions.png` |
| `feature_extraction_comparison.py` | 特征提取方法对比 | — | `ch01_feature_extraction.png` |
| `fourier_2d.py` | 二维傅里叶变换 | — | `ch01_fourier_2d.png` |
| `time_freq_analysis.py` | 时频分析（STFT/小波） | scipy | `ch01_time_freq_*.png` |
| `random_signals.py` | 随机信号与功率谱 | scipy | `ch01_random_signals.png` |
| `signal_detection.py` | 信号检测与假设检验 | scipy | `ch01_signal_detection.png` |
| `parameter_estimation.py` | 已知模板的幅度估计（LS＝MLE、高斯后验、重复试验与 CRB） | numpy、matplotlib | `ch01_parameter_estimation.png` |
| `music_algorithm.py` | 实／复信号的子空间维数与 MUSIC 局部峰；导入不绘图，直接运行保留原两组图 | numpy、scipy、matplotlib | `ch01_matrix_decomposition*.png` |
| `stochastic_processes_demo.py` | 理论分布、平稳 AR(1) 与固定观测的 Kalman 对照；导入不运行 | numpy / matplotlib | `ch01_stochastic_processes.png` |

#### 测试文件：`tests/test_ch01_dsp.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestFFTSpectrum` | FFT 输出形状、对称性、频率检测精度、噪声鲁棒性 |
| `TestPositionalEncoding` | PE 形状、数值稳定性、周期性、无 NaN |

幅度估计的解析后验、重复试验方差与 CRB、偏差—方差分解，以及第 2 章 MMSE 对照的梯度与数据独立性，见 `tests/test_estimation_experiments.py`。

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch01_dsp.py tests/test_estimation_experiments.py -q
```

---

### 第2章：优化与机器学习

> ⭐ **完全离线** — 仅需 numpy, matplotlib，无需任何 API 或模型

#### 主力脚本（`make run-exp-ch02`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `linear_logistic_regression.py --workflow` | 训练更新、验证集选学习率与选定模型的测试评价 | `assets/ch02_training_workflow.png`；逐步记录见 `data/generated/ch02_training_workflow/metrics.json` | 依配置与 CPU 而变 |
| `lms_vs_adam.py` | 等更新/样本访问预算的训练 MSE 与独立测试对照 | `assets/ch02_lms_vs_adam.png` | 依配置与 CPU 而变 |
| `mmse_vs_nn.py` | 已知高斯 MMSE 参考与神经网络；独立训练/验证/测试，验证选学习率 | `assets/ch02_mmse_vs_nn.png` | <1s |

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `linear_logistic_regression.py` | 线性回归 MSE、从 logits 稳定计算的二元交叉熵与训练分类边界；`--seed` 固定数据和初始化 | — | `ch02_linear_logistic_regression.png` |
| `convex_analysis_demo.py` | 稳定步长下的条件数、越界反例与对偶；导入不运行 | numpy、matplotlib | `ch02_convex_analysis.png` |
| `decision_tree_random_forest.py` | 决策树与随机森林 | — | `ch02_decision_tree_random_forest.png` |
| `svm_kernel.py` | 同观测上的 NumPy 目标与边界；`--workflow` 用 SVC 作独立划分对照 | 默认核心依赖；工作流需 `.[classical]` | `ch02_svm_kernel.png`；工作流目录中的 `metrics.json`、`comparison.png` |

SVM 函数调用统一使用 `regularization` 表示平均 Hinge 目标中的正则系数。`train_linear_svm` 保留的历史 `c` 参数仅是该系数的别名，不是 SVC 的 `C`；新代码不要混传两种名称。NumPy 返回键 `alpha` 保存带符号的核展开系数，不是 SVC 的对偶乘子或支持向量列表；真实计数读取 `--workflow` 的报告。

#### 测试文件：`tests/test_ch02_optimization.py`、`tests/test_ch02_ml_extended.py`、`tests/test_training_workflow.py`

| 文件 | 测试类 | 覆盖内容 |
|------|-------|---------|
| `test_training_workflow.py` | 函数级测试 | 手算与数值梯度、数据划分、验证选型、测试隔离、结果输出 |
| `test_ch02_optimization.py` | `TestLMSOptimizer` | LMS 收敛、权重估计 |
| `test_ch02_optimization.py` | `TestAdamOptimizer` | Adam 收敛、Adam vs LMS 性能 |
| `test_ch02_ml_extended.py` | `TestLinearRegression` | 线性回归收敛、参数估计 |
| `test_ch02_ml_extended.py` | `TestMMSEvsNN` | MMSE 与神经网络估计对照 |
| `test_ch02_ml_extended.py` | `TestLogisticRegression` | 逻辑回归收敛、分类准确率 |
| `test_ch02_ml_extended.py` | `TestSVM` | SVM 收敛性 |
| `test_svm_workflow.py` | 目标与对照流程 | 有限差分、单步更新、同数据、训练集标准化、验证选型与支持向量来源 |
| `test_regression_tree_contracts.py` | 回归与树实践 | 极端分数、标签类型／形状、交叉熵梯度、单步更新、更新后指标、CLI 种子、图例色向、正文任务执行与森林概率聚合 |
| `test_ch02_ml_extended.py` | `TestDecisionTree` | 基尼不纯度、纯节点判定 |
| `test_ch02_ml_extended.py` | `TestRandomForest` | Bootstrap 采样 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch02_optimization.py tests/test_ch02_ml_extended.py tests/test_training_workflow.py tests/test_svm_workflow.py tests/test_regression_tree_contracts.py -q
```

---

### 第3章：深度学习快速通道

`mnist_cnn.py` 同时输出 `assets/ch03_representation_learning.png` 与 `data/generated/ch03_representation/{metrics.json,probe.npz}`，比较同一测试样本训练前后的核、特征图和概率。`--learning-rate`、`--epochs` 与 `--report-dir` 可用于另存训练对照，专项测试见 `tests/test_representation_learning.py`。

> ⭐ **完全离线** — 仅需 numpy, matplotlib，无需任何 API 或模型（所有脚本纯 numpy 手写实现）

#### 主力脚本（`make run-exp-ch03`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `polynomial_vs_mlp.py` | 多项式拟合 vs MLP 对比 | `assets/ch03_polynomial_vs_mlp.png` | <1s |
| `mnist_cnn.py` | 十类合成条纹上的 CNN 训练（非 MNIST，纯 NumPy） | `assets/ch03_mnist_cnn.png` | 依配置与 CPU 而变 |
| `rnn_structure.py` | RNN 隐状态演化可视化 | `assets/ch03_rnn_structure.png` | <1s |

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `detection_segmentation_demo.py` | 目标检测与分割对比 | — | `ch03_yolo_vs_segmentation.png` 等 |
| `sequence_models_1d_signal.py` | 固定卷积/递推/距离加权与内容相关 Q/K/V 聚合，均未训练 | — | `ch03_sequence_models.png` |

#### 测试文件：`tests/test_ch03_deep_learning.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestPolynomialVsMLP` | MSE 梯度、输出形状、损失变化、同数据同初始化预算对照与训练均值基线 |
| `TestCNNStructure` | CNN 卷积与池化结构 |
| `TestRNNStructure` | 隐状态形状、隐状态演化、激活值有界性 |
| `TestSequenceModels1DSignal` | 一维序列模型输出与形状 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch03_deep_learning.py -q
```

---

### 第4章：Transformer详解

> ⭐ **完全离线** — 仅需 numpy, matplotlib，无需任何 API 或模型

#### 主力脚本（`make run-exp-ch04`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `self_attention.py` | 自注意力机制计算与可视化 | `assets/ch04_self_attention.png` | <1s |

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `causal_mask_demo.py` | 因果掩码可视化 | — | `ch04_causal_mask.png` |
| `scaled_attention_demo.py` | 缩放点积注意力演示 | — | `ch04_scaled_attention.png` |
| `positional_encoding.py` | 位置编码热力图 | — | `ch04_positional_encoding.png` |
| `graph_theory_demo.py` | 图论基础与注意力图 | **networkx** | `ch04_graph_theory.png`, `ch04_attention_graph.png` |

#### 测试文件：`tests/test_ch04_transformer.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestSelfAttention` | 注意力输出形状、权重归一化、多头注意力 |
| `TestTransformerBlock` | LayerNorm 稳定性、前馈网络 |
| `TestTransformerDemos` | 因果 Mask、缩放与位置编码实验入口 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch04_transformer.py -q
```

---

### 第5章：LLM基础

`tiny_attention_lm.py` 另保存 `data/generated/ch05_learning_trace/trace.json`，包含同一输入的逐张量前向、一次独立句子更新和生成记录，由 `tests/test_tiny_attention_lm.py` 核对。

**依赖：** numpy, matplotlib, scipy（离线脚本）；openai 或 anthropic（API 脚本）
**安装（离线）：** `pip install -e .`
**安装（API）：** `pip install -e ".[llm]"`

#### 主力脚本——离线（`make run-exp-ch05`，9 个）

这 9 个脚本使用 NumPy、Matplotlib 和小型人工语料，在 CPU 上离线运行。其中微型语言模型执行梯度训练；其他示例包含分词计算、矩阵近似、公式曲线与假设数据绘图。

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `bpe_tokenization.py` | BPE 分词算法演示 | `assets/ch05_bpe_tokenization.png` | <1s |
| `scaling_laws.py` | 幂律曲线与离散评分示意 | `assets/ch05_scaling_laws.png` | <1s |
| `tiny_attention_lm.py` | 微型因果注意力模型：交叉熵训练与逐步生成 | `assets/ch05_tiny_attention_lm.png` | 依配置与 CPU 而变 |
| `autoregressive_generation.py` | 手工 logits 的单步采样分布对照 | `assets/ch05_autoregressive_generation.png` | <1s |
| `training_data_composition.py` | 假设 token 配比与对照记录示例 | `assets/ch05_training_data_composition.png` | <1s |
| `model_families_evolution.py` | 模型架构、交付方式与选型记录 | `assets/ch05_model_families_evolution.png` | <1s |
| `lora_visualization.py` | LoRA 参数量可视化 | `assets/ch05_lora_visualization.png` | <1s |
| `rlhf_pipeline.py` | 偏好训练目标与合成奖励/KL 曲线 | `assets/ch05_rlhf_pipeline.png` | <1s |
| `benchmark_comparison.py` | 假设分数、区间与运行开销对照 | `assets/ch05_benchmark_comparison.png` | <1s |

#### 主力脚本——API（`make run-exp-ch05-api`）

| 脚本 | 说明 | 运行条件 |
|------|------|---------|
| `llm_api_demo.py` | 基本调用、Prompt 工程、ICL、多轮对话 | 本地 llama.cpp / Ollama **或** 任一 API Key |

```bash
# 离线（本地 llama.cpp / Ollama）
llama.cpp 或 Ollama 启动本地 OpenAI 兼容服务，例如 `http://localhost:8000/v1` 或 `http://localhost:11434/v1`
python code/ch05_llm_basics/llm_api_demo.py

# 国内 API
export DEEPSEEK_API_KEY="your-key"
python code/ch05_llm_basics/llm_api_demo.py
```

#### 测试文件：`tests/test_ch05_llm_basics.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestScalingLaws` | 损失随模型/数据规模下降规律 |
| `TestInContextLearning` | Few-shot 学习、Prompt 工程效果 |
| `TestTokenization` | Token 计数 |
| `TestChapter5Demos` | 第 5 章离线实验入口与结果结构 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch05_llm_basics.py -q
```

---

### 第6章：LLM应用

跨章实例从 [6.5](../06_llm_applications/05_system_design.md)定义“按描述找图”的请求与输出，在第 7 章训练投影器，第 8 章比较压缩配置；该实例不调用 LLM。

默认演示和已保存结果的复算均可离线运行。下面的历史绘图脚本使用教学设定或轻量计算；真实提示实验的模型重跑需额外准备权重与依赖，不调用付费 API。

第 6 章最低实践优先运行：

```bash
python -m projects.prompt_comparison.main
python -m projects.prompt_comparison.tool_workflow
python -m projects.prompt_comparison.plot
```

第一条复算公开 BGL 日志的真实模型输出，第二条检查合成只读工具流程，第三条生成 `assets/ch06_prompt_real_comparison.png`。数据许可、独立划分、失败样本与可选模型重跑见[项目说明](../../projects/prompt_comparison/README.md)。

第 5—8 章新增入口分别说明计算层次：

```bash
python code/ch05_llm_basics/grpo_math.py
python -m projects.prompt_comparison.lora_training
python -m projects.prompt_comparison.workstation
```

第一条计算固定候选的优势、裁剪与 KL，不训练模型；后两条默认复算真实 LoRA 和 CPU 测量报告。真实训练／生成需按[项目说明](../../projects/prompt_comparison/README.md)显式指定固定模型快照，默认测试与文档构建不加载外部模型。

#### 章节实验（`make run-exp-ch06`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `prompt_demo.py` | Zero-shot / Few-shot / CoT 场景示意，不是 Benchmark | `assets/ch06_prompt_techniques.png` | <1s |
| `finetuning_demo.py` | LoRA 不同 rank 下参数量对比 | `assets/ch06_lora_parameters.png` | <1s |
| `rag_demo.py` | 字符 n-gram 词法向量基线与二维 embedding 几何示意 | `assets/ch06_rag_vector_search.png` | <1s |
| `agent_demo.py` | ReAct Agent 框架演示（规则替代 LLM） | `assets/ch06_agent_error_accumulation.png` | <1s |
| `system_design_demo.py` | 基于显式场景假设的方案选型图，不是通用排名 | `assets/ch06_system_design.png` | <1s |

#### 测试文件：`tests/test_ch06_llm_applications.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestRAGSystem` | 文档检索、上下文增强 |
| `TestFineTuning` | LoRA 参数量随 rank 的变化 |
| `TestAgentFramework` | Agent 决策逻辑 |
| `TestPromptAndSystemDesign` | 示意数据标记、图表输入和方案结构 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch06_llm_applications.py -q
```

---

### 第7章：多模态LLM

**依赖（主力脚本）：** numpy, matplotlib
**依赖（重度脚本）：** torch, Pillow, seaborn, openai-clip（仅 `clip_alignment_demo.py`）
**安装（主力）：** `pip install -e .`
**安装（重度）：** `pip install -e ".[hf]"` 并下载模型

#### 主力脚本（`make run-exp-ch07`，完全离线，8 个）

> ⭐ **这些脚本完全离线，仅用 numpy/matplotlib，无需 PyTorch / 模型**

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `vit_patches.py` | ViT 图像分块可视化 | `assets/ch07_vit_patches.png` | <1s |
| `clip_similarity.py` | CLIP 余弦相似度演示（模拟向量） | `assets/ch07_clip_similarity.png` | <1s |
| `high_resolution_processing.py` | 高分辨率动态分块演示 | `assets/ch07_high_resolution_processing.png` | <1s |
| `qwen_vl_analysis.py` | 图像尺寸与视觉 token 预算 | `assets/ch07_qwen_vl_analysis.png` | <1s |
| `architecture_diagrams.py` | ViT vs CNN 结构对比、温度参数效果 | `assets/ch07_vit_cnn_comparison.png`, `assets/ch07_temperature_effect.png` | <1s |
| `explainer_diagrams.py` | 固定与可变网格的视觉—语言接口、融合策略、输入分辨率 | `assets/ch07_architecture_comparison.png` 等 4 张 | <1s |
| `multimodal_applications.py` | 应用输入、指标与失败模式 | `assets/ch07_multimodal_applications.png` | <1s |
| `case_studies.py` | 案例处理流程与验收指标 | `assets/ch07_case_studies.png` | <1s |

#### 离线章节项目：图文检索与音频对齐

新增两个独立入口，均使用 NumPy／Matplotlib，无需下载权重：

| 命令 | 内容与输出 | 专项测试 |
|---|---|---|
| `make run-project-alignment-training` | 训练 64 参数投影器；`projects/image_text_retrieval/outputs/alignment_training/` 保存记录与分数；`assets/ch07_alignment_training.png` 展示训练和匹配变化 | `tests/test_alignment_training.py` |
| `make run-project-retrieval-comparison` | 同一任务的权重载荷、质量与本机计时；输出 `outputs/system_comparison/metrics.json` 与 `assets/ch08_retrieval_system_comparison.png` | `tests/test_retrieval_system_comparison.py` |

两个章节项目可独立运行，不包含在 `make run-exp-ch07` 中：

```bash
make run-project-image-text-retrieval
make run-project-audio-event-detection
make run-project-audio-robustness
make run-project-audio-compression
```

均只需核心依赖。结果保存在对应项目的 `outputs/`；音频项目还生成时间平移对照图与 `audio/*.wav` 试听文件。完整实验设计与解释见[图文项目](../../projects/image_text_retrieval/README.md)和[音频项目](../../projects/audio_event_detection/README.md)。

`run-project-audio-robustness` 单独运行固定模板的噪声与频率失配对照，输出 `robustness_metrics.json` 和 `audio_robustness.png`；它不改变默认音频实验或下载模型。

`run-project-audio-compression` 比较 STFT 时间分箱，输出 `compression_metrics.json`：记录检索质量、数组字节数和本机预热批次计时。数组存储与算法计时的边界见[第 8.6 节](../08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么)。

本地真实音频的数据检查使用 `make validate-project-audio-data ESC_ROOT=/path/to/ESC-50 ESC_REVISION=COMMIT_ID_40_HEX`，须替换目录与完整提交号。该入口不下载数据，不包含在默认章节实验中；数据格式、冻结清单与部分检查模式见[项目使用说明](../../projects/audio_event_detection/README.md#本地真实音频清单校验)。

尚无本地录音时，可显式运行 `make prepare-project-audio-data` 联网获取官方固定版本的四类子集，约 71 MB；缓存到被 Git 忽略的 `data/external/esc10-four-class/`，生成冻结清单和 Git blob 校验记录。默认测试不会调用这个入口，详见[数据准备说明](../../projects/audio_event_detection/README.md#从官方固定版本准备四类录音)。

清单校验后，可运行 `make run-project-audio-real-baseline ESC_ROOT=/path/to/ESC-50 ESC_MANIFEST=/path/to/esc10_manifest.json`，比较全局与分箱频带特征的类别原型，并输出分类与多正样本检索报告。固定版本四类录音的首次结果已记录，详见[基线说明](../../projects/audio_event_detection/README.md#本地录音的类别原型与检索基线)与[真实结果](../../projects/audio_event_detection/REAL_AUDIO_RESULTS.md)。

真实音频的 [`real_encoder.py`](../../projects/audio_event_detection/real_encoder.py)增加独立 CLAP 对照，复用原清单、原型报告和同一组类别文本；不重新拟合基线。协议、固定 safetensors 修订和显式缓存准备见[音频—文本编码器对照](../../projects/audio_event_detection/REAL_ENCODER_COMPARISON.md)。`tests/test_real_audio_encoder.py` 仅验证重采样、测试集隔离、多正样本评价与措辞对照，不用夹具结果声称模型有效。

#### 公开图文数据：COCO + CLIP

[真实图文检索入口](../../projects/image_text_retrieval/COCO_RETRIEVAL.md)与默认离线项目分开运行：`prepare_coco.py` 筛选许可、关联多描述并冻结文件哈希；`real_retrieval.py` 使用固定修订的 CLIP，复用共享双向指标并保存错误报告。已完成 50 图/250 描述的真实推理与助手错误样本检查，环境和结果见[COCO 实测报告](../../projects/image_text_retrieval/COCO_RESULTS.md)。独立数据池上的参数训练见下文，不能与该评价图库混用。

已有数据时可用 `make prepare-project-image-text-data COCO_CAPTIONS=... COCO_IMAGES=... COCO_MANIFEST=...` 校验；推理使用 `make run-project-image-text-real COCO_IMAGES=... COCO_MANIFEST=... COCO_OUTPUT=...`。图片与模型下载只通过文档中的显式 CLI 参数开启；推理需要可选视觉依赖，默认 CPU、仅用模型缓存。

专项测试 `tests/test_coco_retrieval.py` 使用离线夹具，不下载 COCO 或模型，不产生真实模型成绩。

真实特征训练使用独立的 [`real_alignment.py`](../../projects/image_text_retrieval/real_alignment.py)，复用同一 CLIP 编码器与多正样本损失。先以 `prepare_coco --exclude-manifest` 排除旧评价图库，再按图分组；准备命令、冻结配置与实测结果见[投影训练记录](../../projects/image_text_retrieval/REAL_ALIGNMENT.md)。本次验证损失降低，测试首位命中未变且图→文 mAP 回退。`tests/test_real_alignment.py` 只检查离线契约，不用夹具结果冒充实测。

图像描述使用 [`caption_generation.py`](../../projects/image_text_retrieval/caption_generation.py)，固定 BLIP 修订、CPU float32 和贪心解码，对原图与低细节版本各生成一次。已有 10 图/20 条真实输出，记录见[生成与视觉检查](../../projects/image_text_retrieval/CAPTION_GENERATION.md)；前 3 图由助手逐项检查，独立人工复核尚待完成。`tests/test_caption_generation.py` 只用离线图像夹具。

工作站实测使用 [`workstation_benchmark.py`](../../projects/image_text_retrieval/workstation_benchmark.py)，先核对参考报告与像素，再预热并重复计时。已有当前工作站 CPU float32 的 60 次调用、延迟分布及进程 RSS，[完整记录](../../projects/image_text_retrieval/WORKSTATION_BASELINE.md)区分加载时间、调用延迟与生命周期峰值。`tests/test_workstation_benchmark.py` 检查计时分组、预热排除、输出比较与内存单位，不下载模型或产生机器成绩。GPU、端侧和功耗仍未测量。

同脚本显式选择 `--precision dynamic-int8 --quant-engine x86` 可转换 CPU 线性层，默认入口不变。[动态 INT8 对照](../../projects/image_text_retrieval/WORKSTATION_INT8.md)已独立重测 FP32 和 INT8 各 60 次，保存 170 层转换覆盖、转换时间、RSS 阶段及输出变化；不能因调用更快就视为任务质量通过。`compare_reports()` 在比较前核对模型、输入、线程与计时协议，`tests/test_dynamic_quantization.py` 只用小模块和假报告检查这些契约。

[`prepare_caption_review.py`](../../projects/image_text_retrieval/prepare_caption_review.py)从已有报告和经校验的本地图像准备[独立复核材料](../../projects/image_text_retrieval/CAPTION_REVIEW.md)，不加载模型或下载数据。公开给审阅者的目录只含输入视图、A/B 描述与空白事实字段；精度映射与源报告身份单独保存。首次材料已生成，6 个视图／12 条描述仍待独立判断。`tests/test_caption_review.py` 验证选择、输出稳定性、匿名映射、像素与拒绝覆盖，不产生事实质量成绩。

[`memory_diagnostics.py`](../../projects/image_text_retrieval/memory_diagnostics.py)是独立的 Linux 内存诊断入口，不改计时基线。它读取各阶段 `smaps`，按解析后的模型缓存文件、共享库、匿名映射和其他文件分组，并检查普通参数存储指针；不展开量化权重或清理缓存。[实测记录](../../projects/image_text_retrieval/MEMORY_DIAGNOSTICS.md)区分映射驻留、逻辑参数容量和未细分的匿名占用。`tests/test_memory_diagnostics.py` 用固定映射文本与存储替身验证单位、分组、路径空格和去重，不下载模型。

真实输入预算使用 [`input_budget.py`](../../projects/image_text_retrieval/input_budget.py)，默认命令 `python -m projects.image_text_retrieval.input_budget` 只读取指标、复算时延摘要并校验编码位置。显式 `--run-model` 使用固定本地 CLIP 与原50图／250描述，四个新进程分别运行224、160、96和96放回224；不自动下载、训练或挑选部署配置。完整协议、600次前向、位置 hook、双向检索与RSS见[输入预算记录](../../projects/image_text_retrieval/INPUT_BUDGET.md)。`python -m projects.image_text_retrieval.plot_input_budget` 从保存记录生成中文图，`tests/test_input_budget.py` 只验证离线契约与保存结果。

#### Qwen生成预算：回看记录与实际运行分开 {#qwen-generation-budget}

`python -m projects.image_text_retrieval.generation_budget` 只复算保存的计时与稳定性，不加载权重。单图接口与三档GPU实测已完成，教学入口分别见 [7.4输入案例](../07_multimodal_llm/03_high_resolution.md#generation-budget-case)和 [8.6资源案例](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)。`generation_interface` 默认只提示显式运行条件，不执行模型。

真实Qwen运行需缓存权重、数据、CUDA BF16和匹配接口的版本；本次使用Python3.12.16、PyTorch2.8.0+cu128、Transformers4.57.1，具体命令及文件版本见 [单图协议](../../projects/image_text_retrieval/GENERATION_INTERFACE.md)。历史CLIP输入预算的环境已不存在，旧报告保留原版本，不以当前环境重写。不要把通用依赖的最低版本当作所有真实模型接口均兼容的保证。

`automatic_caption_checks` 默认只做保存文本的机械检查，仍需显式指定新输出目录；`--run-clip` 才读取已缓存CLIP并计算匹配分数。Qwen事实抽查只在需要时进行，详见 [自动评价说明](../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)。这些新入口尚未加入Notebook，不改变默认章节实验。

#### 重度脚本（`make run-exp-ch07-heavy`，需额外依赖 + 下载模型）

> 该脚本不属于默认实验，会下载 CLIP 权重；实际大小和缓存位置以当前依赖版本为准。

| 脚本 | 说明 | 额外依赖 | 外部资源 |
|------|------|---------|---------|
| `clip_alignment_demo.py` | 真实 CLIP 图文对齐热力图 | torch, Pillow, seaborn, openai-clip | 首次运行下载 CLIP 权重 |

```bash
# 重度脚本安装
pip install -e ".[hf]"
pip install openai-clip  # clip_alignment_demo 额外需要
```

#### 测试文件：`tests/test_ch07_multimodal.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestVisionTransformer` | 图像分块逻辑、patch embedding |
| `TestSimilarityCalculation` | 余弦分数、温度缩放 logits 与模拟向量可复现性 |
| `TestHighResolutionProcessing` | 动态分块方法、分辨率自适应 |
| `TestChapter7Demos` | 第 7 章离线实验入口与结果结构 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch07_multimodal.py -q
```

---

### 第8章：LLM工程实践

> ⭐ **完全离线** — 使用标准库和 numpy，不需要 API、模型下载或 GPU

#### 主力脚本（`make run-exp-ch08`）

| 脚本 | 说明 | 输出 | 运行时间 |
|------|------|------|---------|
| `quantization_demo.py` | 合成权重上的量化误差、剪枝上界和蒸馏示意 | 终端输出 | <1s |
| `inference_benchmark.py` | KV cache 公式与延迟/吞吐模拟，不是硬件实测 | 终端输出 | <1s |
| `cost_calculator.py` | 使用示意价格卡演示成本算术 | 终端输出 | <1s |
| `llm_engineering_demo.py` | 可注入模型目录、成本、重试与告警阈值 | 终端输出 | <1s |

#### KV cache 接口与单位 {#kv-cache-units}

`inference_benchmark.py` 使用 `estimate_kv_cache_mib` 与 `kv_cache_mib`，缓存量以 MiB（1024² 字节）报告。旧名称 `estimate_kv_cache_mb` 与 `kv_cache_mb` 为兼容别名，数值同样是 MiB，不是十进制 MB。新调用使用带 `_mib` 的名称。

#### 测试文件：`tests/test_ch08_engineering.py`

| 测试类 | 覆盖内容 |
|-------|---------|
| `TestCompressionScripts` | 量化误差、剪枝内核边界和蒸馏示意 |
| `TestInferenceBenchmarkScripts` | KV cache、GQA 与模拟吞吐 |
| `TestCostCalculatorScripts` | 示意价格卡、缓存和路由成本 |
| `TestModelSelection` | 可注入模型目录和筛选条件 |
| `TestCostOptimization` | 请求规模与 token 成本算术 |
| `TestRetryStrategy` | 重试条件与退避上限 |
| `TestMonitoring` | 性能指标采集、错误追踪 |

```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ch08_engineering.py -q
```

---

## 常见问题

> 环境安装、虚拟环境、PyTorch/CUDA 问题见 [附录B 常见问题](B_environment_setup.md#常见问题)。

### Q1: 如何配置 LLM API 密钥？

凭据注入、接口地址与第 5 章调用步骤统一见[API 配置](B_api_configuration.md#设置环境变量)。不要把密钥或包含密钥的完整环境输出贴入日志、Notebook 或问题报告。

### Q2: LLM API 调用超时或失败？

先核对脚本实际选择的服务与模型，再按[API 故障排查](B_api_configuration.md#常见问题)检查错误信息、权限和配额。本地服务的进程、端口与变量优先级见[本地推理](B_local_inference.md#常见问题)。

### Q3: 如何降低 LLM API 的成本？

- 按任务难度和失败成本路由模型，并用当前价格卡重新计算
- 减少 token 数量（缩短 prompt 和 response）
- 使用缓存和批处理
- 参考 [8.4 成本计算](../08_llm_engineering/03_cost_optimization.md)记录请求量、输入输出长度和缓存口径；应用流程与执行记录见 [6.5](../06_llm_applications/05_system_design.md)

### Q4: 如何在离线环境中运行代码？

某些实验需要网络连接（LLM API 调用），但可以：
- 运行第1-4章的默认轻量实验（图论绘图另需可选依赖）
- 运行第5章、第6章、第8章的默认离线实验
- 运行第7章默认离线实验（不下载模型）
- 使用本地模型替代 API（如 Ollama、LLaMA）
- 预先缓存 API 响应

---

## 获取帮助

- 环境配置问题：[附录B](B_environment_setup.md)
- 提交 Bug：[GitHub Issue](https://github.com/datawhalechina/signal-to-intelligence/issues)
