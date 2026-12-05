# 第 5 章：LLM 基础

第 4 章解释注意力怎样聚合输入，本章用下一 token 目标训练这些参数，再逐步生成文本。随后比较训练数据、模型架构、微调、偏好优化与评估。

<div class="concept-diagram" tabindex="0" role="region" aria-label="语言模型训练与生成关系图，可横向滚动">

![LLM 从预测到生成的统一链路](../public/diagrams/ch05-llm-prediction-generation.svg)

</div>

*章节主图：从词表概率处分别追踪训练与生成。实线表示计算或数据关系，虚线表示参数更新。*

窄屏可横向滚动，或[打开 SVG 原图](../public/diagrams/ch05-llm-prediction-generation.svg)放大查看。

读图时可以跟踪同一个前缀：训练用真实后继检查预测分布，生成则从该分布选择 token。注意力参与形成上下文表示，词表输出层将表示映射为预测分布；训练损失与生成选择是后续的不同操作。具体计算见 [5.1 预训练](01_pretraining.md)。

## 小节目录

先在 5.1 跑通微型语言模型，再沿数据、架构和后训练方法阅读。各阶段的损失、数据与参数变化在对应小节解释。

| 小节 | 要回答的问题 |
|---|---|
| [5.1 预训练](01_pretraining.md) | 分词、因果注意力和交叉熵怎样连接训练与生成？ |
| [5.2 训练数据](02_training_data.md) | 怎样清洗、去重并按固定预算比较数据配比？ |
| [5.3 模型家族与选型](03_model_families.md) | 架构、训练路线与交付方式怎样影响选择？ |
| [5.4 微调与 LoRA](04_finetuning.md) | 示范数据怎样训练输出，低秩更新减少哪些参数？ |
| [5.5 后训练与奖励反馈](05_rl_alignment.md) | 怎样从示范、偏好和组内奖励构造参数更新？ |
| [5.6 模型评估](06_evaluation.md) | 怎样比较任务结果、偏好、事实正确性与开销？ |

后续按任务分两条路线：文本应用进入[第 6 章](../06_llm_applications/README.md)，比较输入、参数、资料与执行流程；多模态可在掌握 5.1 后进入[第 7 章](../07_multimodal_llm/README.md)，结合第 4 章检查表示与配对。两条路线都由[第 8 章](../08_llm_engineering/README.md)承接运行测量，不要求先完成全部应用方法。

## 最低实践任务

```bash
python code/ch05_llm_basics/tiny_attention_lm.py
```

这个 CPU 离线实验实际训练微型因果注意力模型。保存交叉熵曲线、因果注意力图和逐步生成记录；比较 `<bos> red signal` 与 `<bos> blue signal` 的下一 token 概率，再固定模型修改温度。默认图使用贪心生成；温度对照需显式设置 `greedy=False`，具体代码见 [5.1 的分布与采样练习](01_pretraining.md#prefix-temperature-practice)。

结合结果说明：哪些参数在训练时更新，已知前缀的训练位置怎样批量计算，以及生成时怎样把新 token 加回上下文。采样细节见 5.1。

## 代码实验

| 入口 | 实际执行什么 |
|---|---|
| [`tiny_attention_lm.py`](../../code/ch05_llm_basics/tiny_attention_lm.py) | 微型语言模型训练、前缀预测和生成 |
| [`bpe_tokenization.py`](../../code/ch05_llm_basics/bpe_tokenization.py) | BPE 合并与词表构建 |
| [`autoregressive_generation.py`](../../code/ch05_llm_basics/autoregressive_generation.py) | 固定 logits 上的温度、top-k 和 top-p 采样 |
| [`lora_visualization.py`](../../code/ch05_llm_basics/lora_visualization.py) | 构造矩阵的 SVD 近似误差与低秩参数量 |
| [`grpo_math.py`](../../code/ch05_llm_basics/grpo_math.py) | 固定候选的组内优势、正负裁剪项与精确 KL；不训练模型 |
| [真实 LoRA 更新与重载](../../projects/prompt_comparison/README.md#小规模-lora-更新与独立重载) | 冻结小模型、更新 q/v 适配器，并分别检查机制和任务结果 |

其余配比、架构、奖励/KL 曲线与评估示例，以及需密钥的 API 实验，见[代码运行指南](../appendix/C_code_guide.md)。各图的数据来源与是否训练在对应正文说明。

## 专题阅读

| 遇到的问题 | 阅读入口 |
|---|---|
| 预测代价、压缩与配对依赖怎样联系 | [概率与编码算例](extensions/information_theory_basics.md) |
| 数据、并行配置、训练预算与恢复记录怎样配合 | [训练过程](extensions/llm_training_details.md) |
| PPO、KL、DPO 与组内奖励的目标怎样核对 | [训练目标](extensions/alignment_details.md) |
| 多步观测、工具行动与终点奖励怎样接入训练 | [交互轨迹与策略训练](extensions/agentic_rl.md) |
| 更新空间、额外序列与部署代价怎样比较 | [参数高效微调方法对照](extensions/finetuning_survey.md) |
| 怎样划分样本、记录逐条评分与复核裁判分歧 | [评估设计](extensions/evaluation_survey.md) |
| 生成时哪些历史计算可以复用 | [生成与缓存复用](extensions/inference_optimization.md) |
