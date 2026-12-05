# 5.1 预训练：从 Transformer 到语言模型

**核心问题：** 怎样用文本构造下一 token 训练目标，再用训练后的模型逐步生成文本？

**前置章节：** [第4章：Transformer详解](../04_transformer/README.md)

---

## 从 Transformer 到语言模型

第 4 章介绍了自注意力、位置编码和残差连接。构造语言模型时，还要确定文本的输入形式、词表输出层和训练目标。

可以先查看[本章训练与生成关系图](README.md)：上排是共享的前向计算，中排用真实后继产生损失并更新参数，下排在参数固定时选择 token、继续生成。注意力负责聚合可见位置的信息，下一 token 的概率还需要词表输出层与 softmax。

构造自回归语言模型至少需要确定以下部分：

```
Transformer 架构
    ↓ 用 tokenizer 把文本转换为 token ID
    ↓ 选择 Decoder-only 结构并使用因果掩码
    ↓ 定义自回归训练目标（预测下一个 token）
GPT 风格的语言模型
    ↓ 大规模数据 + 大规模计算
LLM
```

---

## Tokenization：把文字变成数字

神经网络只能处理数字，文字必须先转换为 token（词元）。

### 为什么常用子词或字节级 token

**字符或字节级：** 词表较小并能覆盖新输入，但同一文本通常会产生更长序列。

**单词级：** 序列较短，但词表容易膨胀，未登录词、形态变化、多语言和代码处理更困难。

### BPE 与其他子词方法

BPE 通过反复合并训练语料中高频的相邻符号来构造词表，初始符号可以是字符或字节。WordPiece、Unigram 等方法采用其他词表构造策略。

```
初始：把文本拆成字符
      h e l l o   w o r l d

迭代：找最高频的相邻字符对，合并
      第1轮：'l' + 'o' 最频繁 → 'lo'
      h e l lo   w o r l d
      第2轮：'h' + 'e' 最频繁 → 'he'
      he l lo   w o r l d
      ...直到词表达到目标大小（如 50,000）
```

**常见结果：** 高频片段更可能被合并，低频文本由较小片段组合。具体切分取决于 tokenizer 的词表、预分词规则和字节处理方式。

```
示意："lower" → ["low", "er"]
实际结果：必须用目标模型对应的 tokenizer 验证
```

| 设计选择 | 常见影响 | 需要观察 |
|---------|---------|---------|
| 较小词表 | 参数较少、序列通常较长 | 目标文本的切分结果与 token 数 |
| 较大词表 | 序列可能较短、Embedding 参数更多 | 参数开销与验证集上的任务效果 |

词表大小还会影响多语言公平性、数字和代码切分、上下文占用及模型参数量，应在目标数据上统计 token 数和切分案例。

---

## Token Embedding：从离散符号到连续向量

Tokenization 把文字变成整数 ID（如 "cat" → 1234），Embedding 层再用 ID 查表，取出对应的连续向量。

### token ID 怎样查表得到嵌入向量

每个 token ID 对应一个可学习的向量，存储在 **Embedding 矩阵** 中：

```
词表大小 = 50,000，向量维度 = 4096

Embedding 矩阵形状：[50000, 4096]

"cat"（ID=1234）→ 取第 1234 行 → 一个 4096 维向量
```

这个向量是 token 的初始连续表示，在训练过程中和模型其他参数一起学习。它本身不包含当前上下文；经过 Transformer 后才形成上下文化表示。

训练后，部分语义或用法相近的 token 可能在向量空间中呈现可观察结构：

```
"cat"、"dog"、"kitten" 的表示可能比无关 token 更接近
```

这种关系取决于 tokenizer、训练目标、数据和所观察的层，不能把单个 embedding 距离直接当作完整语义判断。

### 从文本切分、向量查表到词表概率

```
文本 → Tokenizer → Token IDs → Embedding 层 → Token 向量序列
                                                    ↓
                                            Transformer 层（注意力 + FFN）
                                                    ↓
                                            输出向量 → 预测下一个 token 的概率
```

输出端的投影层可以与 Embedding 矩阵**共享权重**（weight tying），让同一组参数用于输入查表和输出打分，从而减少参数量。

---

## Decoder-only 架构

三种架构的可见范围和输入输出路径见 [4.4 完整架构](../04_transformer/04_architecture.md)。本节选用 Decoder-only：因果自注意力处理已有前缀，词表头为每个位置输出后继概率，不再单独经过编码器与交叉注意力。

**训练目标统一：** 连续文本可以通过移位构造每个位置的下一 token 标签；指令遵循等应用行为仍需要相应数据或运行时设计。

```
输入：The cat sat on the
目标：cat sat on the mat
```

上例在五个位置同时构造预测目标，训练时可以并行计算这些位置的损失。

**与自回归生成对应：** 对话、写作和代码生成可以表示为“给定前缀，预测后续 token”；因果掩码防止训练时读取未来输入。

**堆叠同类 block：** Decoder-only 通过因果自注意力处理前缀，各层沿用相同的基本结构，便于组织训练与推理计算。

---

## 预训练：在无标注文本上学习

### 逐任务标注的成本

```
任务1：需要 10 万条标注数据
任务2：需要 10 万条标注数据
任务3：需要 10 万条标注数据
```

逐任务标注可能昂贵。经典迁移学习和共享表示也能复用模型；大规模预训练进一步把同一训练目标应用到更广泛的文本数据。

### 用右移一位的文本构造预测目标

用文本自身移位构造监督信号，训练模型预测下一个 token。这通常称为自监督预训练：不需要人工逐条标注，但仍需要数据收集、许可、清洗和治理。

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(w_t \mid w_1, w_2, \ldots, w_{t-1})$$

降低这个目标的误差需要利用多类统计结构：
- **语法**：哪些 token 序列常见且结构成立
- **语义**：当前上下文与候选 token 是否相容
- **事实关联**：训练文本中哪些实体和属性经常共同出现
- **任务模式**：示例、问题和答案通常如何组织

训练后，可以通过问答、代码补全等任务检查这些模式的使用效果。

### 选取下一 token 并追加到输入前缀

训练好的模型如何生成文字？

```
输入 prompt：["The", "cat"]
    ↓ 模型预测下一个 token 的概率分布
    P("sat") = 0.3, P("is") = 0.2, P("was") = 0.15, ...
    ↓ 采样
    选择 "sat"
    ↓ 把 "sat" 加入序列，继续预测
输入：["The", "cat", "sat"]
    ↓ 预测下一个...
```

每次只生成一个 token，然后把它加入输入，再预测下一个——这就是**自回归**（auto-regressive）。

| 采样策略 | 方法 | 效果 |
|---------|------|------|
| Greedy | 每次取概率最大的 token | 确定但重复 |
| Temperature | 调整概率分布的"尖锐度" | 控制随机性 |
| Top-k | 只从概率最高的 k 个中采样 | 避免低概率词 |
| Top-p (nucleus) | 从累积概率达到 p 的最小候选集合中采样 | 候选数随分布变化 |

比较采样策略时，固定模型、任务与随机种子，同时记录重复、事实错误和任务完成情况。

---

## 下一 token 预测不等于事实验证

语言模型训练奖励的是：在给定前缀下，为训练语料中出现的后继 token 分配更高概率。它没有内置机制去查询事实来源或验证一句话是否真实。

```text
训练目标：拟合条件 token 分布
      ↓
可能得到：流畅表达、常见事实关联、任务格式
      ≠
自动得到：来源追溯、事实验证、可靠的不确定性估计
```

当训练数据包含冲突或过时内容、提示超出训练分布、上下文证据不足，或采样选择了低概率分支时，模型可能生成语言连贯但事实错误的内容，通常称为“幻觉”。这不是单一故障原因，也不能只靠降低 temperature 消除。

因此，事实敏感任务还需要结合来源明确的上下文、检索或工具、输出引用、规则/执行验证以及失败样本评测。第 6 章会进一步比较 Prompt、RAG、微调和 Agent 分别改变哪一部分。

---

## 与第4章的连接

| 第4章概念 | 在 LLM 中的体现 |
|----------|---------------|
| Decoder-only + 因果掩码 | GPT 的核心架构，保证生成时不看未来 |
| 位置表示 | 不同 LLM 使用学习式位置、相对偏置、RoPE 等不同方案；长度外推需实测 |
| 残差连接 + 归一化 | 改善深层优化条件，仍需配合初始化、学习率和数值精度 |
| FFN 层 | 对每个 token 的表示做非线性变换；部分研究用键值记忆作解释 |

---

## 实验：分词、训练与逐步生成

### 观察 BPE 合并后的词表变化

![BPE Tokenization](../public/assets/ch05_bpe_tokenization.png)

*图5.1a：BPE 分词算法演示——词表构建过程与常见 token 的合并规则。*

**代码文件：** [`code/ch05_llm_basics/bpe_tokenization.py`](../../code/ch05_llm_basics/bpe_tokenization.py)

**运行方式：** `python code/ch05_llm_basics/bpe_tokenization.py`

### 固定 logits，比较温度、top-k 与 top-p

![Autoregressive Generation](../public/assets/ch05_autoregressive_generation.png)

*图5.1c：同一组手工 logits 经过 temperature、top-k、top-p 后的单步概率分布；右下示意生成循环的操作顺序。*

**代码文件：** [`code/ch05_llm_basics/autoregressive_generation.py`](../../code/ch05_llm_basics/autoregressive_generation.py)

**运行方式：** `python code/ch05_llm_basics/autoregressive_generation.py`

### 实验：从因果注意力训练到逐步生成 {#tiny-attention-lm}

```bash
python code/ch05_llm_basics/tiny_attention_lm.py
```

实验条件如下：

| 项目 | 设置 |
|---|---|
| 数据 | `red/blue`、`signal/tone/wave` 和 `rises/falls` 组成的六个人工句子；训练与结果展示使用同一语料 |
| 词表 | 按空格切分，加入 `<bos>` 与 `<eos>` |
| 模型 | 单头因果注意力、残差连接与词表投影；省略 FFN、LayerNorm 和多层堆叠，是完整 Transformer 的简化实验 |
| 运行 | NumPy 与 Matplotlib，CPU 离线运行 |
| 观察内容 | 训练语料上的交叉熵、注意力权重与生成步骤 |

计算分为三步：

1. **表示与聚合**：token ID 查嵌入表，加固定正弦位置表示，经过单头 Q/K/V 因果注意力并与输入相加。
2. **预测与训练**：输入 `<bos> red signal rises`，目标右移为 `red signal rises <eos>`。每个位置只能读取自身及左侧输入；词表投影加 softmax 后计算平均交叉熵。嵌入、Q/K/V 投影和词表投影都参与梯度更新。
3. **生成与停止**：给定 `<bos> red`，仅取最后位置的 logits，选择下一 token、追加到前缀、重新前向计算，遇到 `<eos>` 或长度上限停止。默认图使用贪心选择；`generate(greedy=False, temperature=..., seed=...)` 才执行随机采样。

### 逐张量核对注意力、词表概率与一次参数更新

同一命令还输出 `data/generated/ch05_learning_trace/trace.json`。先检查 `learning_trace.before`；默认输入四个位置、隐藏维度 12、词表大小 9：

| 记录字段 | 形状 | 核对方法 |
|---|---|---|
| `input_ids`、`target_ids` | 各 4 | 输入与下一 token 标签移位一格 |
| `embedding`、`position_added` | 4×12 | 查表向量与加入固定位置后的表示 |
| `q`、`k`、`v` | 各 4×12 | 对同一输入进行三个参数投影 |
| `attention_weights` | 4×4 | 对 $QK^T/\sqrt{12}$ 加因果 Mask，沿 Key 轴 softmax |
| `attention_output`、`hidden` | 各 4×12 | $AV$ 与残差 $X+AV$ |
| `logits`、`probabilities` | 各 4×9 | 词表投影与沿词表轴的 softmax |
| `token_losses` | 4 | 各位置真实后继的 $-\log p$，平均后得到训练目标 |

`learning_trace.parameter_updates` 保存每组参数的更新前值、梯度与更新后值，可逐项核对 $\theta'=\theta-\eta\nabla L$。这里用独立初始化模型对一个句子更新一步，学习率为 0.05；它用于核对计算，与随后六句语料的整批训练分开。`learning_trace.after` 是这一步更新后的前向记录。

再检查 `trained_forward` 和 `generation`：前者是完整训练后的四位置预测，后者每次只取增长前缀的最后一行 logits。比较两者可区分“已知输入位置批量计算”和“尚未生成的 token 必须逐步产生”。本模型省略 FFN、LayerNorm 和多层堆叠；第 4.4 节解释完整 block 的组成，本实验追踪其中的注意力—预测路径。

![微型因果注意力模型的训练与生成](../public/assets/ch05_tiny_attention_lm.png)

*图5.1d：左侧为训练交叉熵，中间为因果注意力权重，右侧记录每步前缀、选中 token 及其概率。*

训练损失为何停在约 0.45？六个句子共享 `<bos>`，其后两种颜色各占一半；每种颜色后三种名词各占三分之一。模型根据当前前缀给这些后继分配概率。按每句四个预测位置平均，最优经验交叉熵为 $(\ln 2+\ln 3)/4\approx0.4479$ nats。曲线接近这个值，说明模型拟合了这些条件分布。

<span id="prefix-temperature-practice"></span>

比较 `red/blue signal` 之后的预测，再固定模型改变温度，区分参数学习与采样选择。在仓库根目录运行以下代码，只训练一次；两组对照复用同一模型：

```python
import numpy as np
from notebooks.bootstrap import load_code_module
demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
result = demo.run_experiment()
model = result["model"]
for prefix in ["<bos> red signal", "<bos> blue signal"]:
    ids = model.encode(prefix)
    logits, weights, _ = model.forward(ids)
    probabilities = np.exp(logits[-1] - logits[-1].max())
    probabilities /= probabilities.sum()
    print(prefix, dict(zip(model.tokens, probabilities)))

for temperature in (0.5, 1.0, 2.0):
    ids, trace = model.generate(prefix="<bos> red signal", greedy=False,
                                temperature=temperature, seed=42)
    print("temperature:", temperature,
          "first-step probabilities:", np.round(trace[0]["probabilities"], 4))
    print("generated:", " ".join(model.tokens[i] for i in ids))
```

先比较相同前缀下的第一步概率，再看整段输出。温度改变分布的集中程度；固定随机种子便于复跑，但不同温度仍可能采到相同句子。温度对照阶段不再更新参数，也不评价事实正确率。

---

## 选读：规模规律与训练路线

<span id="scaling-laws-规模与训练损失的经验关系"></span>
<span id="gpt-系列演化-作为训练路线案例"></span>

完成微型训练后，可在[训练专题](extensions/llm_training_details.md)继续比较模型规模、数据与计算预算，以及 GPT 系列的训练路线案例。Scaling Laws 是特定实验范围内的经验关系，不能直接从这个六句语料实验外推到大型模型。

## 本节小结

- **Tokenization（BPE）** 解决了文字到数字的转换，在序列长度和词表覆盖之间取得平衡
- **Decoder-only** 与因果语言建模和自回归生成直接对应，是生成式 LLM 的常见架构之一
- **预训练** 用下一 token 预测学习文本中的语法、语义和任务模式，迁移效果需要按任务验证
- **训练与生成** 共享模型计算；前者用真实后继计算损失并更新参数，后者选出新 token 后继续预测
- **微型实验的损失** 反映对六句语料条件分布的拟合，不能据此判断未见文本的泛化能力
- **事实正确性** 不是下一 token 损失自动保证的属性，需要证据、工具和专门评测补充

---

**下一节：** [5.2 训练数据](02_training_data.md)
