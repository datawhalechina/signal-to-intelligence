# 代码运行指南

按章查实验命令、依赖和输出。首次运行先选[本机、远程 Notebook 或容器](B_environment_setup.md#选择运行方式)。

---

## 目录

1. [快速命令](#快速命令)
2. [目录职责与项目入口](#目录职责与项目入口)
3. [依赖总览](#依赖总览)
4. [代码实验清单](#代码实验清单)
5. [常见问题](#常见问题)

---

## 快速命令

在仓库根目录运行。例如：

```bash
python code/ch01_dsp/fft_spectrum.py
make run-exp-ch01
```

各章的批量命令列在[实验清单](#代码实验清单)中；`make run-all-exp` 运行默认离线实验，`make help` 列出其他目标。部分脚本会更新 `assets/` 中的图片；需要保留上次输出时，先查脚本是否支持指定输出路径。

<span id="常用-make-命令"></span>
<span id="目录职责与项目入口"></span>

综合实验按[项目索引](../../projects/README.md)选择，运行环境、数据、完整命令和结果由对应项目说明提供。

---

<span id="🎯-快速判断-我能运行什么"></span>

## 按运行条件选择实验

<span id="场景-1️⃣-只有-cpu、完全离线"></span>
<span id="场景-2️⃣-有国内-api-deepseek-阿里云-或-本地-llama-cpp-ollama"></span>
<span id="场景-3️⃣-有-gpu-能下载模型权重"></span>
<span id="场景-4️⃣-使用-google-colab"></span>

| 运行条件 | 实验入口 |
|---|---|
| 本机 CPU，不连接模型服务 | 从[依赖总览](#依赖总览)和[代码实验清单](#代码实验清单)选择默认轻量实验。 |
| 已配置远程 API 或本地兼容服务 | 看[第 5 章 API 脚本](#主力脚本——api-make-run-exp-ch05-api)，按对应指南连接。 |
| 要运行真实模型 | 查所选[项目的环境和权重要求](../../projects/README.md)；旧版 CLIP 单脚本另见[第 7 章重度演示](#第7章-多模态llm)。 |
| 用 Notebook 逐步运行 | [Notebook 指南](../../notebooks/README.md)列出文件、Colab 链接和各章实践入口。 |

---

## 依赖总览

核心依赖按[环境配置](B_environment_setup.md#快速开始)安装；只有所选实验用到时，才准备可选依赖。

| 章节 | 核心依赖 | 可选依赖 | API / 外部资源 |
|------|---------|---------|--------------|
| 第1章 DSP | numpy, matplotlib, scipy | — | — |
| 第2章 优化 | numpy, matplotlib | scikit-learn（`.[classical]`，SVC 对照） | — |
| 第3章 深度学习 | numpy, matplotlib | — | — |
| 第4章 Transformer | numpy, matplotlib | networkx¹ | — |
| 第5章 LLM基础 | numpy, matplotlib, scipy | openai, anthropic² | llama.cpp / Ollama（本地）或任一 API Key |
| 第6章 LLM应用 | numpy, matplotlib | langchain, faiss-cpu³ | — |
| 第7章 多模态 | numpy, matplotlib | torch, Pillow, seaborn, openai-clip⁴ | `clip_alignment_demo.py` 首次运行下载 CLIP 权重⁵ |
| 第8章 工程实践 | numpy | — | — |

**注释：**
1. `networkx` 仅 `ch04_transformer/graph_theory_demo.py` 使用，不在 `make run-exp-ch04` 中：`pip install networkx`
2. 可选；`llm_api_demo.py --provider local` 连接已配置的本地兼容服务；远程 API 需显式选择提供商并提供相应密钥，失败不切换服务
3. `make run-exp-ch06` 运行 Prompt、微调、RAG、Agent 与系统选型的轻量模拟，无需安装 langchain/faiss
4. 旧 CLIP 重度演示使用 `pip install openai-clip torch pillow seaborn`；真实图文／音频项目另按各自说明准备锁定环境。
5. `clip_alignment_demo.py` 首次加载权重可能联网；确认缓存、磁盘与许可后再运行。

要运行真实模型或准备数据，按[模型与数据获取](B_model_sources.md)核对来源、版本和许可。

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
| `time_frequency_core.py` | Ricker 核、CWT 卷积与尺度—频率换算，供时频脚本复用 | scipy | 返回数组，不单独生成图片 |
| `random_signals.py` | 随机信号与功率谱 | scipy | `ch01_random_signals.png` |
| `signal_detection.py` | 信号检测与假设检验 | scipy | `ch01_signal_detection.png` |
| `parameter_estimation.py` | 已知模板的幅度估计（LS＝MLE、高斯后验、重复试验与 CRB） | numpy、matplotlib | `ch01_parameter_estimation.png` |
| `music_algorithm.py` | 实／复信号的子空间维数与 MUSIC 局部峰；导入不绘图，直接运行保留原两组图 | numpy、scipy、matplotlib | `ch01_matrix_decomposition*.png` |
| `stochastic_processes_demo.py` | 理论分布、平稳 AR(1) 与固定观测的 Kalman 对照；导入不运行 | numpy / matplotlib | `ch01_stochastic_processes.png` |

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

---

### 第3章：深度学习快速通道

`mnist_cnn.py` 默认将两张图写入 `assets/`，将 `metrics.json` 和 `probe.npz` 写入 `data/generated/ch03_representation/`。指定 `--report-dir` 后，四个产物全部写入指定目录。用不同目录保存两次运行，再按 [3.2 的学习率对照](../03_deep_learning_fast/02_cnn_essence.md#固定同一输入-比较训练前后的表示与预测)比较同一测试样本的核、特征图和概率。

本章的脚本用 NumPy 和 Matplotlib 在 CPU 上运行，不下载数据或预训练权重。Notebook 需要额外的 [Jupyter 依赖](../../notebooks/README.md#安装并启动)；真实图像检测使用[视觉检测项目](../../projects/vision_detection_comparison/README.md)的独立环境。

#### 主力脚本（`make run-exp-ch03`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `polynomial_vs_mlp.py` | 多项式拟合与 MLP 对照，报告无噪参考 MSE | `assets/ch03_polynomial_vs_mlp.png` | 依 CPU 而变 |
| `mnist_cnn.py` | 十类合成条纹上的卷积层与分类头训练 | 见上面的四项产物 | 依配置与 CPU 而变 |
| `rnn_structure.py` | RNN 状态计算示意 | `assets/ch03_rnn_structure.png` | 依 CPU 而变 |

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `detection_segmentation_demo.py` | 画出合成图上预设的框和像素掩码 | — | `assets/ch03_yolo_vs_segmentation.png`、`assets/ch03_segmentation_mask_overlay.png` |
| `sequence_models_1d_signal.py` | 固定卷积/递推/距离加权与内容相关 Q/K/V 聚合，均未训练 | — | `ch03_sequence_models.png` |

---

### 第4章：Transformer详解

> ⭐ **完全离线** — 仅需 numpy, matplotlib，无需任何 API 或模型

#### 主力脚本（`make run-exp-ch04`）

| 脚本 | 说明 | 输出图表 | 运行时间 |
|------|------|---------|---------|
| `self_attention.py` | 自注意力机制计算与可视化 | `assets/ch04_self_attention.png` | <1s |

只跑这个脚本时，可以按 [Quickstart](../../README.md#本地运行)用 `--output` 把图保存在 `data/generated/`。

#### 扩展脚本（按需运行）

| 脚本 | 说明 | 额外依赖 | 输出图表 |
|------|------|---------|---------|
| `causal_mask_demo.py` | 因果掩码可视化 | — | `ch04_causal_mask.png` |
| `scaled_attention_demo.py` | 缩放点积注意力演示 | — | `ch04_scaled_attention.png` |
| `positional_encoding.py` | 位置编码热力图 | — | `ch04_positional_encoding.png` |
| `graph_theory_demo.py` | 图论基础与注意力图 | **networkx** | `ch04_graph_theory.png`, `ch04_attention_graph.png` |

---

### 第5章：LLM基础

`tiny_attention_lm.py` 运行 5.1 的教学模型 `TinyAttentionLM`，并保存 `data/generated/ch05_learning_trace/trace.json`：同一输入的逐张量前向、一次独立句子更新，以及六句语料训练后的生成记录。按[第 5 章首做命令](../05_llm_basics/README.md#最低实践任务)指定 `--output-dir`，图片和记录会一起保存到该目录。

离线脚本使用核心依赖；API 脚本按服务选择 `.[llm]` 可选依赖和运行条件。

<span id="主力脚本——离线-make-run-exp-ch05-9-个"></span>

#### 主力脚本——离线（`make run-exp-ch05`，10 个）

这组脚本可在 CPU 上离线运行。其中 `TinyAttentionLM` 在六句人工语料上更新参数；其余脚本用于演示分词、生成、训练目标或评估方法。

| 脚本 | 说明 | 输出 | 运行时间 |
|------|------|---------|---------|
| `bpe_tokenization.py` | BPE 分词算法演示 | `assets/ch05_bpe_tokenization.png` | <1s |
| `scaling_laws.py` | 幂律曲线与离散评分示意 | `assets/ch05_scaling_laws.png` | <1s |
| `tiny_attention_lm.py` | 微型因果注意力模型：交叉熵训练与逐步生成 | `assets/ch05_tiny_attention_lm.png` | 依配置与 CPU 而变 |
| `autoregressive_generation.py` | 手工 logits 的单步采样分布对照 | `assets/ch05_autoregressive_generation.png` | <1s |
| `training_data_composition.py` | 假设 token 配比与对照记录示例 | `assets/ch05_training_data_composition.png` | <1s |
| `model_families_evolution.py` | 模型架构、交付方式与选型记录 | `assets/ch05_model_families_evolution.png` | <1s |
| `lora_visualization.py` | LoRA 参数量可视化 | `assets/ch05_lora_visualization.png` | <1s |
| `rlhf_pipeline.py` | 偏好训练目标与合成奖励/KL 曲线 | `assets/ch05_rlhf_pipeline.png` | <1s |
| `grpo_math.py` | 用固定候选核对组内优势、裁剪和参考策略约束，不执行模型训练 | 终端 JSON | <1s |
| `benchmark_comparison.py` | 假设分数、区间与运行开销对照 | `assets/ch05_benchmark_comparison.png` | <1s |

#### 主力脚本——API（`make run-exp-ch05-api`）

| 脚本 | 说明 | 运行条件 |
|------|------|---------|
| `llm_api_demo.py` | 基本调用、Prompt 工程、ICL、多轮对话 | `--provider local` 或显式选择远程提供商及其凭据 |

远程调用的凭据与命令见 [API 配置](B_api_configuration.md#运行第-5-章-api-实验)；连接已启动的 Ollama 或其他兼容服务，见[本地推理](B_local_inference.md#配置环境变量与运行第-5-章实验)。`make run-exp-ch05-api` 不传 `--provider`，运行前先核对终端的 `LLM_PROVIDER`。

---

### 第6章：LLM应用

跨章实例从 [6.5](../06_llm_applications/05_system_design.md)定义“按描述找图”的请求与输出，在第 7 章训练投影器，第 8 章比较压缩配置；该实例不调用 LLM。

默认演示和已保存结果的复算均可离线运行。下面的历史绘图脚本使用教学设定或轻量计算；真实提示实验的模型重跑需额外准备权重与依赖，不调用付费 API。

第 6 章可先比较提示，或做一次订单流程。想比较提示，在仓库根目录运行：

```bash
python -m projects.prompt_comparison.main
```

这条命令复算公开 BGL 日志的真实模型输出。数据许可、独立划分、失败样本与可选模型重跑见[项目说明](../../projects/prompt_comparison/README.md)。想做订单流程，从 [6.4](../06_llm_applications/04_agent.md#实验-运行规则模拟的工具循环-查看调用记录)保存一次结果，6.5 继续读取同一份 JSON。需要重绘教材中的提示对照图时，才运行 `python -m projects.prompt_comparison.plot` 更新 `assets/ch06_prompt_real_comparison.png`。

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

---

### 第7章：多模态LLM

默认脚本使用核心依赖；旧版 CLIP 演示的额外依赖见下方对应条目，真实项目按各自说明准备。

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

<span id="离线章节项目-图文检索与音频对齐"></span>
<span id="公开图文数据-coco--clip"></span>
<span id="qwen-generation-budget"></span>

#### 多模态项目入口

| 想做什么 | 到哪里运行 |
|---|---|
| 在 CPU 上复算合成图文匹配，或切换到真实图片 | [图文项目](../../projects/image_text_retrieval/README.md)，真实检索另查 [COCO + CLIP](../../projects/image_text_retrieval/COCO_RETRIEVAL.md) |
| 从音频原型对照走到冻结编码器 | [音频项目](../../projects/audio_event_detection/README.md)，真实录音按项目准备固定数据 |
| 查看图像描述，或用真实模型重新生成 | [项目生成路线](../../projects/image_text_retrieval/README.md#generation-route)，重跑需按所选协议准备数据和权重 |
| 比较 Qwen 输入预算 | [预算记录与离线复算](../../projects/image_text_retrieval/GENERATION_BUDGET.md)，重新推理见[单图协议](../../projects/image_text_retrieval/GENERATION_INTERFACE.md) |

#### 重度脚本（`make run-exp-ch07-heavy`，需额外依赖 + 下载模型）

该脚本不属于默认实验。按下表准备额外依赖和 CLIP 权重；本地没有缓存时可能联网下载。脚本在 CUDA 可用时使用 GPU，否则使用 CPU。CPU 路径可用于功能验证，运行速度要在自己的环境中测量。

| 脚本 | 说明 | 额外依赖 | 外部资源 |
|------|------|---------|---------|
| `clip_alignment_demo.py` | 真实 CLIP 图文对齐热力图 | torch, Pillow, seaborn, openai-clip | 首次运行下载 CLIP 权重 |

```bash
# 重度脚本安装
pip install openai-clip torch pillow seaborn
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

<a id="kv-cache-units" name="kv-cache-units"></a>

#### KV cache 接口与单位

`inference_benchmark.py` 使用 `estimate_kv_cache_mib` 与 `kv_cache_mib`，缓存量以 MiB（1024² 字节）报告。旧名称 `estimate_kv_cache_mb` 与 `kv_cache_mb` 为兼容别名，数值同样是 MiB，不是十进制 MB。新调用使用带 `_mib` 的名称。

---

## 常见问题

安装或虚拟环境问题见[环境配置](B_environment_setup.md#常见问题)；连接失败先确定运行的是[远程 API](B_api_configuration.md#常见问题)还是[本地模型](B_local_inference.md#常见问题)。
