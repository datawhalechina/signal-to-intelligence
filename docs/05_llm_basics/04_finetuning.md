# 5.4 微调与 LoRA

**核心问题：** 微调改变什么，LoRA 又减少了哪些训练成本？

在一条翻译示范里，模型读取指令和已有回答，却只对回答词元的预测计入监督损失。LoRA 用这个损失更新少量新增的适配器参数。基础权重仍参与前向计算，但不更新；相比全量微调，需要保存梯度和优化器状态的参数更少。

翻译例子说明损失怎么算。后面的设备告警实验分别检查两件事：保存的适配器能否重载，加载适配器后同一批测试日志的分类有没有变准。

---

## 用指令—回答样本计算回答 token 的损失

监督微调（Supervised Fine-Tuning，SFT）使用“指令—回答”样本继续训练语言模型：

```text
[指令] 将 "Hello, world!" 翻译成中文。
[回答] 你好，世界！
```

沿用 [5.1 的下一 token 目标](01_pretraining.md#用右移一位的文本构造预测目标)。以本教程的**只监督回答**为例：记指令前缀为 `P1 P2`、回答为 `A1 A2`，并在回答末尾加上 `<eos>`。

| 位置上的输入 | `P1` | `P2` | `A1` | `A2` | `<eos>` |
|---|---|---|---|---|---|
| 交给模型的原始标签 | `-100` | `-100` | `A1` | `A2` | `<eos>` |
| 与当前位置输出配对的目标 | 忽略 | `A1` | `A2` | `<eos>` | 无 |

指令末位 `P2` 的输出用来预测回答首词元 `A1`，损失在三个有效目标上取平均。因果掩码决定每个位置能读哪些输入；损失掩码用 `-100` 忽略标签，指令仍可被后续位置读取。

[本节 LoRA 脚本](../../projects/prompt_comparison/lora_training.py)传入上表的原始标签，由因果语言模型内部将输出与下一位置的标签配对。若手写损失，就显式用 `logits[..., :-1, :]` 配 `labels[..., 1:]`；两种方式择一。

SFT 可以调整任务行为、输出格式、术语使用，也可能让模型记住训练样本中的事实。它不保证新增知识能被稳定调用，也不适合频繁更新或需要来源追溯的知识；这类需求通常更适合 RAG 或外部工具。

---

## 全量微调与参数高效微调

全量微调更新所有权重，显存中还需保存梯度和优化器状态。它提供较大的参数更新空间，但训练、存储和版本管理成本较高，也可能使原有任务表现下降。

参数高效微调（PEFT）只训练新增或选定的一小部分参数。LoRA 是常用方法之一。

## 冻结原权重，用低秩矩阵表示参数更新

对于原权重 $\mathbf W_0\in\mathbb R^{d_{out}\times d_{in}}$，LoRA 冻结 $\mathbf W_0$，并学习低秩更新：

$$
\mathbf W=\mathbf W_0+\Delta\mathbf W,
\qquad
\Delta\mathbf W=\frac{\alpha}{r}\mathbf B\mathbf A
$$

其中 $\mathbf A\in\mathbb R^{r\times d_{in}}$、$\mathbf B\in\mathbb R^{d_{out}\times r}$，$\alpha/r$ 是常见缩放约定，$r$ 通常远小于输入和输出维度。不同实现可能采用其他等价参数化，比较配置时要同时记录 rank 和缩放。可训练参数量为：

$$
r(d_{in}+d_{out})
$$

而原矩阵参数量为 $d_{in}d_{out}$。实际参数比例还取决于 LoRA 被插入哪些层，不能仅由 rank 推断。

训练完成后，可将 $(\alpha/r)\mathbf B\mathbf A$ 合并到 $\mathbf W_0$，以减少模型推理时的附加算子；也可以保留独立适配器，在同一基础模型上切换任务。统一维度约定见[附录 A.8](../appendix/A_math_reference.md#a-8-llm-训练与生成)。

rank 与目标模块决定更新空间，数据量和任务差异影响训练效果。比较时保留未微调模型，有条件时加入全量微调基线。

---

<a id="选择训练起点" name="选择训练起点"></a>

## 用训练目标选择数据与比较基线

<span id="对齐-sft-与任务微调"></span>
<span id="微调前先判断瓶颈"></span>

通用指令 SFT 和固定任务微调可以用同一种损失。前者用多任务示范训练指令遵循，后者用特定任务的示范训练所需输出，例如告警标签及其格式。评估时检查目标任务，也保留未参与训练的相邻任务来检查能力是否退化。

按 [5.3 的训练阶段](03_model_families.md#基础模型与指令模型)选择模型起点，固定权重版本、tokenizer 和模板，先保存未微调的测试输出。若还不确定问题出在模型行为、资料不足还是执行流程，先按 [6.2](../06_llm_applications/02_finetuning.md#从错误样本确定训练目标与比较基线)看错误样本，再决定是否微调。

---

## 示例：改变 rank，计算矩阵近似误差与参数量

脚本构造一个低秩目标更新，用 SVD 截断近似它，并按矩阵尺寸计算参数量。观察近似误差与 rank 的关系；实际任务微调还需要数据、训练过程和独立评测。

![LoRA Visualization](../../assets/ch05_lora_visualization.png)

*图5.4：左图示意 $\Delta W=BA$ 的矩阵尺寸，中图为目标更新的截断近似误差，右图按矩阵尺寸计算可训练参数量。*

**代码文件：** [`code/ch05_llm_basics/lora_visualization.py`](../../code/ch05_llm_basics/lora_visualization.py)  
**运行方式：** `python code/ch05_llm_basics/lora_visualization.py`

改变 rank 和目标矩阵尺寸，计算可训练参数量及其占比。

---

## 实验：从矩阵说明进入真实更新与重载

```bash
python -m projects.prompt_comparison.lora_training
```

这条命令读取[已保存的 BGL LoRA 记录](../../projects/prompt_comparison/lora_results.json)。在这次真实训练中，Qwen2.5-0.5B-Instruct 的基础权重保持不变，只更新了注意力中 Q、V 投影的低秩适配器；具体配置和重跑方式见[项目说明](../../projects/prompt_comparison/README.md#小规模-lora-更新与独立重载)。

报告里的 `trained_parameter_change_norm_sum` 大于零，`frozen_parameters_unchanged` 为真：适配器动了，基础权重没有动。`reload_tokens_equal` 为真，表示新建模型并加载适配器后，测试输出的词元与保存前一致。至于这些输出答得对不对，接着看 [5.6 的逐条评分](06_evaluation.md#compare-lora-test-outputs)。

<span id="本节小结"></span>

---

**扩展阅读：** [参数高效微调方法对照](extensions/finetuning_survey.md)
**下一节：** [5.5 后训练：示范、偏好与奖励反馈](05_rl_alignment.md)
