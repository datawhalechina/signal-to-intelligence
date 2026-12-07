# 5.1 预训练：从 Transformer 到语言模型

**核心问题：** 怎样用原文的下一个词元训练模型，再让训练后的模型逐步生成文本？

本节用 [`TinyAttentionLM`](../../code/ch05_llm_basics/tiny_attention_lm.py) 做实验。这是一个在 CPU 上运行的教学用语言模型：词表只有 9 个词元，每个位置用一个 12 维向量表示。模型保留单头因果注意力、残差和词表输出层，省略 FFN、归一化和多层堆叠。[第 4.4 节](../04_transformer/04_architecture.md#representation-to-token)讲过完整 Transformer 层怎样得到上下文向量；本节用自己的文本输入重新计算。

跟着前缀 `<bos> red signal` 看一次预测：训练时，原文里的下一个词元是 `rises`，用模型给 `rises` 的概率算损失；生成时，只给前缀，模型选出一个词元，接到前缀末尾再预测下一步。

---

<a id="tokenization-把文字变成数字" name="tokenization-把文字变成数字"></a>

## 从文本查到三个输入向量

<span id="从-transformer-到语言模型"></span>
<span id="token-embedding-从离散符号到连续向量"></span>
<span id="token-id-怎样查表得到嵌入向量"></span>
<span id="从文本切分、向量查表到词表概率"></span>

`TinyAttentionLM` 按空格把 `<bos> red signal` 切成三个词元：`<bos>` 是句首标记，另外两个是 `red` 和 `signal`。这一步叫**分词（tokenization）**。随后用词表给三个词元查编号，得到 `[0, 2, 4]`；再以这三个编号为行号，从**嵌入矩阵（embedding matrix）**取出三个可学习的 12 维向量。

<span id="decoder-only-架构"></span>

在同一组参数下，`red` 无论出现在哪里，都查到嵌入矩阵的同一行。`TinyAttentionLM` 给这个查表向量加上当前的位置向量，再通过因果注意力聚合当前位置和左侧的信息，得到随前缀变化的**上下文向量**。因此，查表向量相同的两次 `red`，上下文向量也可能不同。

---

<a id="prefix-hidden-to-vocabulary" name="prefix-hidden-to-vocabulary"></a>

## 每个隐藏向量怎样得到九个词元分数

下面先用**尚未训练的 `TinyAttentionLM`** 做一次前向计算，得到 `<bos>`、`red`、`signal` 各自的上下文向量。词表输出层把每个向量变成九个分数（logits），softmax 再把同一行的九个分数变成九个词元概率。

```python
import numpy as np
from notebooks.bootstrap import load_code_module

prefix_demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
prefix_model = prefix_demo.TinyAttentionLM(seed=42)
prefix_ids = prefix_model.encode("<bos> red signal")
prefix_logits, prefix_weights, prefix_cache = prefix_model.forward(prefix_ids)
prefix_hidden = prefix_cache[-1]
prefix_scores = prefix_hidden @ prefix_model.wo + prefix_model.bias
prefix_probabilities = np.exp(prefix_scores - prefix_scores.max(axis=1, keepdims=True))
prefix_probabilities /= prefix_probabilities.sum(axis=1, keepdims=True)
print("注意力、隐藏表示、词表分数", prefix_weights.shape,
      prefix_hidden.shape, prefix_logits.shape)
print("最后位置的后继概率", dict(zip(prefix_model.tokens, prefix_probabilities[-1])))
```

形状依次为 `(3, 3)`、`(3, 12)`、`(3, 9)`。注意力矩阵每行的三项对应输入来源，词表概率每行的九项对应候选词元；隐藏表示的十二项是特征通道。两种 softmax 分别沿来源和词表归一化。

最后一行对应 `signal` 所在位置。因果注意力让这个位置读到 `<bos> red signal`，所以这一行的九个概率就是这段前缀之后的词表预测。

<a id="预训练-在无标注文本上学习" name="预训练-在无标注文本上学习"></a>

## 同一个前缀怎样用于训练和生成

### 用右移一位的文本构造预测目标

若原文是 `red signal rises`，三个输入位置的真实后继依次是 `red`、`signal`、`rises`。从初始化模型输出的每一行词表概率中，只取真实后继所在的一列来算损失：

| 当前可见前缀 | 真实后继 | 取出的概率（约） |
|---|---|---|
| `<bos>` | `red` | 0.12339 |
| `<bos> red` | `signal` | 0.11530 |
| `<bos> red signal` | `rises` | 0.09219 |

这和第 2 章训练回归模型的步骤一致：先比较预测与目标，再用损失的梯度更新参数。区别是这里预测的是词表上的分布，用真实后继的概率计算交叉熵。真实后继直接来自文本，因此称为**自监督**。

以 $w_0$ 为句首标记，$w_t$ 为第 $t$ 个目标，正文和实验都用每个预测位置的平均交叉熵：

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P(w_t \mid w_0, \ldots, w_{t-1})$$

上表的 $T=3$。完整实验再用 `rises` 所在位置预测句末的 `<eos>`，所以一条训练记录有四个输入位置，各产生一项损失。训练时输入位置都已知，因果掩码使它们可以在一次前向计算中分别得到只依赖各自前缀的概率。

### 选取下一 token 并追加到输入前缀

训练完成后，再把 `<bos> red signal` 给 `TinyAttentionLM`，生成时只用 `signal` 所在位置的那一行概率。从这一行选中 `rises` 后，下一步的输入就是 `<bos> red signal rises`。每步都用固定的模型参数，把刚选出的词元接到末尾再预测，这就是**自回归生成**。

---

<a id="tiny-attention-lm" name="tiny-attention-lm"></a>

## 实验：核对训练损失与逐步生成

```bash
python code/ch05_llm_basics/tiny_attention_lm.py --output-dir data/generated/ch05_learning_trace
```

实验条件如下：

| 项目 | 设置 |
|---|---|
| 数据 | `red/blue`、`signal/tone/wave` 和 `rises/falls` 组成的六个人工句子；训练与结果展示使用同一语料 |
| 词表 | 按空格切分，加入 `<bos>` 与 `<eos>` |
| 模型 | `TinyAttentionLM`，词表 9 个词元、隐藏维度 12 |
| 运行 | NumPy 与 Matplotlib，CPU 离线运行 |
| 观察内容 | 训练语料上的交叉熵、注意力权重与生成步骤 |

计算分为三步：

1. **表示与聚合**：token ID 查嵌入表，加固定正弦位置表示，经过单头 Q/K/V 因果注意力并与输入相加。
2. **预测与训练**：输入 `<bos> red signal rises`，目标右移为 `red signal rises <eos>`。每个位置只能读取自身及左侧输入；词表投影加 softmax 后计算平均交叉熵。嵌入、Q/K/V 投影和词表投影都参与梯度更新。
3. **生成与停止**：给定 `<bos> red`，仅取最后位置的 logits，选择下一 token、追加到前缀、重新前向计算，遇到 `<eos>` 或长度上限停止。默认图使用贪心选择；`generate(greedy=False, temperature=..., seed=...)` 才执行随机采样。

![微型因果注意力模型的训练与生成](../../assets/ch05_tiny_attention_lm.png)

*图5.1d：左侧为六句语料的训练交叉熵；中间是训练完成后，输入 `<bos> red signal` 时的注意力权重；右侧记录从 `<bos> red` 开始的每一步生成。*

训练损失为何停在约 0.45？六个句子共享 `<bos>`，其后两种颜色各占一半；每种颜色后三种名词各占三分之一。模型根据当前前缀给这些后继分配概率。按每句四个预测位置平均，最优经验交叉熵为 $(\ln 2+\ln 3)/4\approx0.4479$ nats。曲线接近这个值，说明模型拟合了这些条件分布。

<a id="check-loss-and-generation" name="check-loss-and-generation"></a>

### 复算一个词元的损失，看生成结果怎样接回输入

打开 `data/generated/ch05_learning_trace/trace.json`，查看两处：

1. **训练记录：用真实后继的概率算损失。** `learning_trace.before` 来自一个单句更新前的初始化模型。对输入的第 3 个位置 `signal`，真实后继是 `rises`，概率约为 `0.09219`。取负自然对数，损失约为 `2.38389`。

   在 `learning_trace.before` 中，先用 `target_ids[2]` 找到正确词元的 ID，再查 `probabilities[2]` 的对应列，用 `token_losses[2]` 核对计算。把这个句子的四项损失取平均，得到更新前的 `mean_cross_entropy`（约 `2.23434`）；上图的曲线则对整批语料取平均。

2. **生成记录：把选出的词元接到末尾。** `generation` 来自六句语料训练完成后的模型。第一步从 `<bos> red` 选出 `signal`，第二步就用 `<bos> red signal` 继续预测。

   在 `generation` 中，把第一步的 `token_id` 接到同一步的 `prefix_ids` 末尾，应得到第二步的 `prefix_ids`。可用 `trained_forward.tokens` 把 ID 换回词元。

<span id="本节小结"></span>
<span id="下一-token-预测不等于事实验证"></span>

下一 token 预测不等于事实验证。损失下降说明模型更贴合这六句训练语料；新输入能否答对，要用未参与训练的样本和任务证据检查。

训练时从每行取真实后继所在的一列；生成时只用最后一行预测下一个词元。训练文本从哪里来、怎样筛选，见 [5.2 训练数据](02_training_data.md)。

<a id="选读-词表构造、采样与参数记录" name="选读-词表构造、采样与参数记录"></a>

## 按需查阅词表、采样与训练记录

<a id="观察-bpe-合并后的词表变化" name="观察-bpe-合并后的词表变化"></a>

### 词表从哪里来

<span id="bpe-与其他子词方法"></span>
<span id="为什么常用子词或字节级-token"></span>

看选读的 [BPE 合并示例](extensions/tokenization_and_sampling.md#观察-bpe-合并后的词表变化)。

<a id="prefix-temperature-practice" name="prefix-temperature-practice"></a>

### 怎样选下一个词元

<span id="固定-logits-比较温度、top-k-与-top-p"></span>

可以先看[固定分数下的采样对照](extensions/tokenization_and_sampling.md#固定-logits-比较温度、top-k-与-top-p)，或直接[用同一个微型模型比较前缀和温度](extensions/tokenization_and_sampling.md#prefix-temperature-practice)。

### 逐张量核对注意力、词表概率与一次参数更新

回到本节的[微型模型训练命令](#tiny-attention-lm)：是 `tiny_attention_lm.py` 写入 `data/generated/ch05_learning_trace/trace.json`。先检查 `learning_trace.before`；默认输入四个位置、隐藏维度 12、词表大小 9：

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

`trained_forward` 保存六句语料训练完成后，对四个已知输入位置一次计算出的结果。`generation` 使用同样的训练后参数，但每一步只取当前前缀最后一行的词元分数；前缀接上新词元后才算下一步。

---

<a id="选读-规模规律与训练路线" name="选读-规模规律与训练路线"></a>

### 按训练预算理解规模规律

<span id="scaling-laws-规模与训练损失的经验关系"></span>
<span id="gpt-系列演化-作为训练路线案例"></span>

完成微型训练后，可在[训练专题](extensions/llm_training_details.md)继续比较模型规模、数据与计算预算。Scaling Laws 是特定实验范围内的经验关系，不能直接从这个六句语料实验外推到大型模型。

---

**下一节：** [5.2 训练数据](02_training_data.md)
