# 第 5 章：LLM 基础

读到「红灯」时，第 4 章的 Transformer 已经算出了当前位置的向量。本章把它变成词表中每个词元的概率。训练时，原文给出下一个词元，模型据此更新参数；生成时，模型选出一个词元，把它接回前缀，再预测一步。两条路径从同一组概率出发。

能续写之后，还要检查模型会不会按要求回答。改变训练样本、增加示范或引入偏好反馈，改变的是模型学到的行为；有没有改好，要回到同一批任务逐条比较。

<div class="concept-diagram" tabindex="0" role="region" aria-label="语言模型训练与生成关系图，可横向滚动">

![LLM 从预测到生成的统一链路](../public/diagrams/ch05-llm-prediction-generation.svg)

</div>

*章节主图：从词表概率分开追踪训练和生成。实线表示计算或数据关系，虚线表示参数更新。*

窄屏可横向滚动，或[打开 SVG 原图](../public/diagrams/ch05-llm-prediction-generation.svg)放大查看。

<a id="最低实践任务" name="最低实践任务"></a>

<a id="复算一个词元的损失-跟踪一步生成" name="复算一个词元的损失-跟踪一步生成"></a>

**动手入口：** [用同一个前缀复算一项训练损失，再跟踪一步生成](01_pretraining.md#tiny-attention-lm)。

## 小节目录

| 小节 | 要回答的问题 |
|---|---|
| [5.1 预训练](01_pretraining.md) | 怎样用原文的下一个词元训练模型，再让模型逐步续写？ |
| [5.2 训练数据](02_training_data.md) | 模型实际读到了哪些数据？怎样在相同 token 预算下比较不同配比？ |
| [5.3 模型家族与选型](03_model_families.md) | 按任务输出和运行条件，怎样缩小模型选择范围？ |
| [5.4 微调与 LoRA](04_finetuning.md) | 怎样用示范回答训练模型？LoRA 冻结哪些权重、只更新哪些参数？ |
| [5.5 后训练与奖励反馈](05_rl_alignment.md) | 示范回答、人工偏好和程序评分分别提供什么训练信号？ |
| [5.6 模型评估](06_evaluation.md) | 格式通过后，怎样检查答案是否正确、说法是否有依据？ |

想追踪同一次 LoRA 实验，可先看 [5.4 哪些参数更新了](04_finetuning.md#实验-从矩阵说明进入真实更新与重载)，再到 [5.6 比较同一批告警日志微调前后的分类结果](06_evaluation.md#compare-lora-test-outputs)。

做文本应用读[第 6 章](../06_llm_applications/README.md)；想了解图像、音频怎样与文字匹配，以及模型怎样看图回答问题，读[第 7 章](../07_multimodal_llm/README.md)；要测同一任务的耗时和内存，再看[第 8 章](../08_llm_engineering/README.md)。

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第5章-llm基础)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 遇到的问题 | 阅读入口 |
|---|---|
| 预测代价、压缩与配对依赖怎样联系 | [概率与编码算例](extensions/information_theory_basics.md) |
| 数据、并行配置、训练预算与恢复记录怎样配合 | [训练过程](extensions/llm_training_details.md) |
| PPO、KL、DPO 与组内奖励的目标怎样核对 | [训练目标](extensions/alignment_details.md) |
| 多步观测、工具行动与终点奖励怎样接入训练 | [交互轨迹与策略训练](extensions/agentic_rl.md) |
| 更新空间、额外序列与部署代价怎样比较 | [参数高效微调方法对照](extensions/finetuning_survey.md) |
| 怎样划分样本、记录逐条评分与复核裁判分歧 | [评估设计](extensions/evaluation_survey.md) |
| 生成时哪些历史计算可以复用 | [生成与缓存复用](extensions/inference_optimization.md) |
| 词表怎么构造，已经有词元分数后又怎么选词？ | [词表构造与采样](extensions/tokenization_and_sampling.md)；[前缀与温度对照](extensions/tokenization_and_sampling.md#prefix-temperature-practice) |
