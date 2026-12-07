# 5.6 模型评估

**核心问题：** 模型按要求给出了答案，怎样判断它真的更准确，而不只是格式正确？

[5.4 的训练记录](04_finetuning.md#实验-从矩阵说明进入真实更新与重载)确认了 LoRA 适配器确实更新，保存后也能重载。本节比较同一批 BGL 告警日志在不加载和加载训练后适配器时的输出。按日志编号对齐两组回答，分别检查格式能否解析、标签是否判对。适配器能重载，不能说明模型判得更准。

---

<a id="compare-lora-test-outputs" name="compare-lora-test-outputs"></a>

## 实验：逐条比较 LoRA 微调前后的输出

<span id="示例-按假设分数、区间和延迟选择候选方案"></span>

运行以下命令复算 [5.4 已保存的测试输出](../../projects/prompt_comparison/lora_results.json)，不下载权重，也不重新训练：

```bash
python -m projects.prompt_comparison.lora_training
```

按 `id` 对齐 JSON 中的 `test_before` 和 `test_after`。先检查 `raw_output` 能否解析成要求的标签格式，再把解析出的标签与 `expected` 比较。可先核对这三条：

| 样本 | 正确标签 | 微调前 → 微调后 | 结果 |
|---|---|---|---|
| `299` | `normal` | `alert` → `normal` | 改善 |
| `104` | `alert` | `alert` → `normal` | 退化 |
| `1203` | `normal` | `alert` → `alert` | 仍然答错 |

| 模型状态 | 测试分类正确 | 测试格式通过 |
|---|---:|---:|
| 微调前 | 13/16 | 16/16 |
| 微调后 | 12/16 | 16/16 |

格式通过数没变，但两条由错变对、三条由对变错。[6.1 的提示对照](../06_llm_applications/01_prompt_engineering.md#实验-同一批告警日志-增加四条示例后发生什么)复用了这批测试日志，只改变输入示例。是否替换模型、再补哪些训练样本，见 [6.2 的错例分析](../06_llm_applications/02_finetuning.md#实验-更新和重载成功-分类结果是否改善)。

首读看 `299` 和 `104` 就够：两条都能读出标签，一个判对了，另一个漏掉了告警。接下来把同样的检查用到一段不能只按标签评分的回答。

---

## 开放式回答怎样拆分成可评分的要求

假设你要给设备助手的一条回答打分。日志里只有告警编号 `E17`；在这个虚构例子里，设备手册规定 `E17` 代表进风温度过高，建议检查进风口。

**模型回答：**「手册说 E17 表示进风温度过高；这次是传感器断线，建议先检查进风口。」

分开记三项：**引用准确**，因为它正确转述了手册；**故障判断缺乏依据**，因为记录和手册都没说传感器断线；**操作建议有依据**，因为检查进风口是手册要求。只记一个总分，就会看不出该修的是引用、判断还是建议。

第一次读到这里，可以进入[第 6 章的应用对照](../06_llm_applications/README.md)。要自己准备样本和评分表，再查[评估设计选读](extensions/evaluation_survey.md#数据污染与切分)；要测同一任务的耗时和内存，看 [8.1](../08_llm_engineering/04_evaluation_benchmark.md)。

<span id="用文本概率与任务测试检查模型输出"></span>

## 按需查阅：概率、任务基准和回答比较

拿到哪种输出，就查对应读法：[观测词元的概率](#困惑度-计算测试-token-的平均负对数似然)、[分类概率](#probability-calibration)、[固定测试题](#基准测试-benchmark)，或[同一问题的两份回答](#通过成对回答收集人工偏好)。

### 困惑度：计算测试 token 的平均负对数似然

**定义：** 模型对测试 token 序列平均负对数似然的指数化结果；在相同计分口径下越低，表示观测 token 条件概率的几何平均越高。

$$
\operatorname{PPL}=\exp\left(
-\frac1N\sum_{i=1}^{N}
\log p_\theta(x_i\mid x_{<i})
\right)
$$

**直觉：** PPL 可以粗略理解为模型面对的“有效候选分支数”，但它不是模型实际枚举候选数量的计数。

例如，两条观测的条件概率从 `[0.9, 0.1]` 变为 `[0.4, 0.4]` 时，PPL 从约 3.33 降至 2.5，算术平均却从 0.5 降至 0.4。PPL 汇总的是对数概率，不能用算术平均代替。

**局限：** 它只衡量指定文本上的语言建模能力，不衡量有用性、事实准确性或安全性。只有 tokenizer、数据集、预处理和对数口径一致时，PPL 才适合直接比较。公式约定见[附录 A.8](../appendix/A_math_reference.md#a-8-llm-训练与生成)。

---

<a id="probability-calibration" name="probability-calibration"></a>

### 概率校准：分数有多高，与结果多可靠分别检查

[1.7 的后验](../01_dsp/07_signal_estimation.md#贝叶斯估计)由指定先验和似然得到；分类器的 softmax 或 sigmoid 输出则是模型的概率估计，需要用有标签数据检查。校准关注：预测某事件概率相近的一组样本中，该事件实际发生的频率是否接近预测值。

先用六条构造的二分类记录比较“预测标签”和“概率评分”。正类概率为 $p_i$，标签为 $y_i\in\{0,1\}$，本例使用二元 Brier 分数 $\tfrac1n\sum_i(p_i-y_i)^2$ 与平均负对数似然，均为越低越好：

```python
import numpy as np

calibration_logits = np.array([4., 4., 4., -4., -4., -4.])
calibration_labels = np.array([1., 1., 0., 0., 0., 1.])
calibration_results = {}
for temperature in (1., 2.):
    scaled_logits = calibration_logits / temperature
    probabilities = 1 / (1 + np.exp(-scaled_logits))
    predictions = probabilities >= .5
    result = {
        "accuracy": float(np.mean(predictions == calibration_labels)),
        "brier": float(np.mean((probabilities - calibration_labels)**2)),
        "nll": float(np.mean(np.logaddexp(0, scaled_logits) - calibration_labels * scaled_logits)),
        "mean_confidence": float(np.mean(np.maximum(probabilities, 1 - probabilities))),
    }
    calibration_results[temperature] = result
    print(temperature, result)
```

两组准确率都是 4/6；温度为 1 时，模型给预测类别的平均概率约为 0.982，而这一组实际只答对约 0.667。温度为 2 时，该概率降至约 0.881，Brier 分数和负对数似然也降低。标签没有改变，概率评分已经不同；这六条数据仍不足以证明模型完全校准或对其他分布可靠。

真实比较应在有标签的校准／验证数据上选择温度，冻结后在独立测试集报告 Brier、负对数似然及按概率区间分组的样本数、平均概率和事件频率。区间少量样本造成的波动也要保留；同一测试集反复选择温度会参与选型。

本例的温度预先指定，未拟合校准器。5.1 的解码温度用于改变采样分布，这里用温度缩放检查固定分类任务的概率；两者数学操作相似，评价目标不同。开放式回答需要先定义“哪项事实正确”及其标签来源，不能直接把一个 token 的概率或回答中的“我很确定”当作整句话的正确概率。拒答阈值可进一步按 [7.1 的接受／拒绝对照](../07_multimodal_llm/01_vision_language.md#retrieval-rejection)设置。

Brier 的二元计分约定、NLL 端点与总体校准条件见[附录 A.10](../appendix/A_math_reference.md#probability-scoring-reference)。

### 基准测试（Benchmark）

多选题可以按正确选项计分，代码生成常用单元测试。选[公开基准](extensions/evaluation_survey.md#常见评测类型)时，先看计分方式与自己的任务是否相近，再锁定数据集版本、评分脚本和提示模板。

---

### 通过成对回答收集人工偏好

人工标注可比较回答是否符合任务要求、表达是否清楚。先给出评分规则，再检查标注者之间的一致性。

#### 同一问题下比较两个回答

给标注者两个模型的回答，让他们选择更好的那个：

```
问题：如何学习编程？

模型A的回答：建议从 Python 开始，先学基础语法...
模型B的回答：编程学习需要循序渐进，首先...

标注者选择：□ A 更好  □ B 更好  □ 差不多  □ 依据不足，无法判断
```

用同一份评分规则，让两位标注者独立判断，单列平局、无法判断和分歧。分歧样本可用来检查评分规则漏写了什么。

#### 在线匿名成对评测

在线成对评测把多次匿名选择汇成相对排名。读到一个排名，先看它比较了哪些问题和回答；需核实事实时，仍要回到原始依据。组织盲评时见[展示顺序、平局与分歧的记录方法](extensions/evaluation_survey.md#人工比较)。

---

### 用模型裁判按评分规则比较回答

给模型裁判同样的告警记录和手册，让它逐项判断「支持／矛盾／依据不足」并指出证据。判断也可能受回答顺序影响，或漏掉无依据的说法；怎么复核，见[模型裁判选读](extensions/evaluation_survey.md#llm-as-judge)。

---

### 指标被优化后的失真

若根据某批题目的错误反复修改提示或模型，这批题已参与方案选择。把它保留为开发或回归材料，再用未参与修改的新问题检查结果。公开题库报告也要留意有没有训练数据重合、评分是否漏掉任务错误；检查方法见[来源切分与重复检查](extensions/evaluation_survey.md#数据污染与切分)。

---

<a id="按知识、解题、代码、指令与安全任务组织评测" name="按知识、解题、代码、指令与安全任务组织评测"></a>

### 按目标任务组合质量指标

先按输出选择指标：概率预测用 PPL 或概率评分，固定答案用任务计分，开放回答用明确维度的比较。任务正确性、回答偏好和安全性分别报告。具体任务继续到 [6.3 的资料与引用](../06_llm_applications/03_rag.md)、[6.4 的工具执行](../06_llm_applications/04_agent.md)或 [7.5 的多模态输出](../07_multimodal_llm/05_applications.md)；事实性题目上的分数不能代替越权、敏感内容或攻击输入的安全检查。

---

**选看：** [分数与延迟示意图](../../assets/ch05_benchmark_comparison.png)及其[绘图脚本](../../code/ch05_llm_basics/benchmark_comparison.py)用预设数值练习设定质量下限和延迟上限。

<span id="本节小结"></span>

---

**扩展阅读：** [评估设计：划分样本、记录评分与复核分歧](extensions/evaluation_survey.md)

**下一章：** [第6章：LLM应用](../06_llm_applications/README.md)
