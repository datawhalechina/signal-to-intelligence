# 选读：词表怎样构造，生成时怎样选词元

BPE 是构造词表及切分规则的一种方法；采样是在模型给词表打分以后，按规则选出下一个词元。[5.1 的 `TinyAttentionLM`](../01_pretraining.md) 已经有固定的九词元词表，按空格切分；下方 BPE 演示独立运行，不改变 `TinyAttentionLM` 的词表。

## BPE 与其他子词方法

<span id="为什么常用子词或字节级-token"></span>

按字符或字节切分可以用较小的基础词表覆盖输入，但序列通常更长；按词切分容易遇到词表外的形式。子词方法在覆盖率和序列长度之间取舍。

BPE 通过反复合并训练语料中高频的相邻符号来构造词表，初始符号可以是字符或字节。WordPiece、Unigram 等方法采用其他词表构造策略。

例如，小语料有两次 `low` 和一次 `lo`。按字符起步，`(l, o)` 出现 3 次，`(o, w)` 出现 2 次；先把 `l o` 合并成 `lo`。下一轮重新计数，`(lo, w)` 出现 2 次，再决定是否合并。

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

在某些模型中，词表输出层与 Embedding 矩阵共享权重（weight tying）：同一组参数既用于输入查表，也用于输出打分。

### 观察 BPE 合并后的词表变化

![BPE 构造词表时相邻片段怎样合并](../../../assets/ch05_bpe_tokenization.png)

*图5.1a：BPE 分词算法演示——词表构建过程与常见 token 的合并规则。*

**代码文件：** [`code/ch05_llm_basics/bpe_tokenization.py`](../../../code/ch05_llm_basics/bpe_tokenization.py)

如需重画教材图，在仓库根目录运行 `python code/ch05_llm_basics/bpe_tokenization.py`。

---

<a id="固定-logits-比较温度、top-k-与-top-p" name="固定-logits-比较温度、top-k-与-top-p"></a>

## 固定 logits，比较温度、top-k 与 top-p

| 采样策略 | 方法 | 效果 |
|---------|------|------|
| Greedy | 每次取概率最大的 token | 每步取最高分；可能重复 |
| Temperature | 将分数除以温度后再归一化 | 温度越低，概率越集中在高分词元 |
| Top-k | 只从概率最高的 k 个中采样 | 排除排名在前 k 之外的词元 |
| Top-p (nucleus) | 从最高概率开始累加，达到 p 就停止，再从保留的词元中采样 | 保留的词元数随分布变化 |

比较采样策略时，固定模型、任务与随机种子，同时记录重复、事实错误和任务完成情况。

![同一组词元分数在温度缩放、top-k 和 top-p 下的概率分布](../../../assets/ch05_autoregressive_generation.png)

*图5.1c：同一组手工 logits 经过 temperature、top-k、top-p 后的单步概率分布；右下示意生成循环的操作顺序。*

**代码文件：** [`code/ch05_llm_basics/autoregressive_generation.py`](../../../code/ch05_llm_basics/autoregressive_generation.py)

如需重画教材图，在仓库根目录运行 `python code/ch05_llm_basics/autoregressive_generation.py`。

<a id="prefix-temperature-practice" name="prefix-temperature-practice"></a>

### 可选练习：比较前缀与采样温度

在仓库根目录运行以下代码，先训练一次 `TinyAttentionLM`。第一组对照固定训练后的参数，比较 `<bos> red signal` 和 `<bos> blue signal` 的下一词元概率。第二组固定同一模型和 `<bos> red signal`，只改采样温度。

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

**返回：** [5.1 的训练与生成实验](../01_pretraining.md#tiny-attention-lm)
