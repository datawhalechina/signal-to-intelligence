# 第 4 章：Transformer

读到「红灯」时，如果要理解当前的「灯」，可以从左边的「红」取信息；用于续写时，还得挡住尚未读到的词。本章用三个位置说明这个过程：先算每个来源占多少权重，再把它们的信息合成当前行的向量。

同一位置可以用多个注意力头取信息，位置编码则让模型区分先后。把注意力、前馈网络、残差和归一化接起来，就得到能层层堆叠的 Transformer Block。

![Transformer 信息流](../public/diagrams/ch04-transformer-information-flow.svg)

*章节主图：先沿输入找到注意力在哪里跨位置取信息，再看前馈网络怎样变换每个位置的特征。*

<a id="最低实践任务" name="最低实践任务"></a>

<a id="改一个未来位置-检查因果掩码" name="改一个未来位置-检查因果掩码"></a>

**动手入口：** [只改一个未来位置，看看当前位置的输出是否变化](01_attention.md#three-position-aggregation)。

## 小节目录

| 小节 | 要回答的问题 |
|---|---|
| [4.1 自注意力](01_attention.md) | 一行来源权重怎样变成当前行的输出向量？ |
| [4.2 多头注意力](02_multihead.md) | 为什么不同头可以取不同信息？各头的什么输出会被拼接？ |
| [4.3 位置编码](03_positional_encoding.md) | 模型通过什么区分同一个词出现在开头还是末尾？ |
| [4.4 完整架构](04_architecture.md) | 残差怎样接起注意力和 FFN？两种归一化顺序差在哪？ |

看到 4.4 [每个位置输出一个上下文向量](04_architecture.md#representation-to-token)后，就可以到 [5.1](../05_llm_basics/01_pretraining.md#prefix-hidden-to-vocabulary)看它怎样变成词表概率。下方选读可按问题回查。

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第4章-transformer详解)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 遇到的问题 | 入口 |
|---|---|
| Query 方向不变，只放大范数，为什么权重也会变？ | [投影、范数与注意力分数](extensions/vector_space_basics.md) |
| 删掉一条有向边，哪一行会重新归一化？ | [删边与 Value 传递练习](extensions/graph_theory_basics.md) |
| 怎么区分减少连接、缩小 KV 缓存和减少显存读写？ | [注意力变体分别改变什么](extensions/attention_variants.md) |

想了解其他输入时，可以看 [4.4 的文本与视觉序列对照](04_architecture.md#同一注意力结构怎样处理文本与视觉-token)；图文对应关系的学习见 [7.1](../07_multimodal_llm/01_vision_language.md)。
