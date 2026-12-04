# 第 4 章：Transformer

沿一次前向计算解释输入表示、位置、注意力和 Mask，再理解残差、归一化与 FFN 怎样组成重复的 block。第 5 章接上词表预测与训练目标，第 7 章把图像和信号组织成向量序列。

![Transformer 信息流](/diagrams/ch04-transformer-information-flow.svg)

*章节主图：输入表示经过位置编码、注意力、前馈网络、残差连接与归一化，得到上下文表示。*

## 小节目录

先按 4.1—4.3 核对张量与权重，再在 4.4 组合完整结构。遇到内积或投影问题时回查线性代数，数值稳定性可回看第 2.4 节。

| 小节 | 要回答的问题 |
|---|---|
| [4.1 自注意力](01_attention.md) | Q/K/V、缩放与 Mask 怎样产生聚合结果？ |
| [4.2 多头注意力](02_multihead.md) | 多个投影子空间怎样计算与合并？ |
| [4.3 位置编码](03_positional_encoding.md) | 顺序与相对距离怎样进入计算？ |
| [4.4 完整架构](04_architecture.md) | 注意力、FFN、残差与归一化怎样组成一层？ |

文本与视觉序列的对照见 [4.4](04_architecture.md#同一注意力结构怎样处理文本与视觉-token)，图文对应关系的学习见 [7.1](../07_multimodal_llm/01_vision_language.md)。

## 最低实践任务

```bash
python code/ch04_transformer/self_attention.py
python code/ch04_transformer/causal_mask_demo.py
```

实验使用合成输入与预设投影展示前向计算。改变一个 token 表示或 Mask，保存修改前后的权重与输出，指出哪些 Key 被屏蔽，以及变化发生在匹配分数还是 Value 聚合。

输入对照：在 `self_attention.py` 的 `build_synthetic_sequence` 函数中，于 `return x` 前加上 `x[0, 0, 1] += 1.0`，重新运行，比较第一个位置的权重与输出。随后恢复输入，再改变Mask，分别观察内容与可见范围的影响。

完成后可运行第 5 章的[微型因果注意力语言模型](../05_llm_basics/01_pretraining.md#tiny-attention-lm)，观察这些计算怎样参与交叉熵训练与逐 token 生成。

## 代码实验

| 入口 | 观察内容 |
|---|---|
| [`self_attention.py`](../../code/ch04_transformer/self_attention.py) | Q/K/V、权重矩阵与输出 |
| [`scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py) | 维度、分数方差与 softmax |
| [`positional_encoding.py`](../../code/ch04_transformer/positional_encoding.py) | 多频率位置表示 |
| [`causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py) | 双向与因果可见范围 |

实验图片和分析见正文，完整脚本与依赖见[代码运行指南](../appendix/C_code_guide.md)。

## 专题阅读

| 遇到的问题 | 入口 |
|---|---|
| 内积、范数、投影和线性变换怎样计算 | [向量空间](extensions/vector_space_basics.md) |
| 怎样用连接图观察聚合路径 | [图与消息传递](extensions/graph_theory_basics.md) |
| 连接、KV 共享、位置与执行方式有哪些改动 | [注意力变体](extensions/attention_variants.md) |
