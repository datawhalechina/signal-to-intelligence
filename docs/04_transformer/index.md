<!-- AUTO-GENERATED from README.md. Do not edit index.md directly. -->

# 第 4 章：Transformer

本章沿一次前向计算解释 Transformer：输入如何表示、位置之间如何交换信息，以及 Mask 如何限制可见范围。

![Transformer 信息流](/diagrams/ch04-transformer-information-flow.svg)

*章节主图：输入表示经过位置编码、注意力、前馈网络、残差连接与归一化，得到上下文表示。*

## 统一视角

```text
token / 输入特征
  → embedding + 位置表示
  → QKᵀ / √dₖ 计算匹配分数
  → mask 限制信息流
  → softmax 权重聚合 V
  → 残差、归一化与 FFN
  → 上下文表示
```

注意力根据当前输入计算加权聚合，与固定卷积核不同；但它仍是矩阵投影、相似度和加权求和的组合。注意力权重可用于观察聚合位置，不等同于模型决策的因果解释。

## 小节目录

| 小节 | 需要回答的问题 |
|---|---|
| [4.1 自注意力](01_attention.md) | Q、K、V、缩放和 Mask 分别做什么？ |
| [4.2 多头注意力](02_multihead.md) | 多个投影子空间如何计算并合并？ |
| [4.3 位置编码](03_positional_encoding.md) | 没有递推或卷积时如何表示顺序？ |
| [4.4 完整架构](04_architecture.md) | Attention、FFN、残差和归一化如何组成 block？ |

可选预备材料：

- [向量空间基础](extensions/vector_space_basics.md)：内积、投影和线性变换。
- [图论基础](extensions/graph_theory_basics.md)：从节点间信息传播观察注意力。
- [注意力变体](extensions/attention_variants.md)：RoPE、MQA/GQA、稀疏注意力与 Flash Attention。

## 与前后章节的连接

- 第 1 章的正弦基函数帮助理解固定正弦位置编码，但现代模型也会使用其他位置表示。
- 第 2 章的数值稳定性对应缩放点积、归一化和残差路径。
- 第 3 章说明多层网络如何学习表示；Transformer block 是一种具体的多层结构。
- 第 5 章在因果掩码下，把每个位置的上下文表示映射为下一个 token 的概率分布。

这些连接用于比较计算结构，不表示 DSP、CNN、RNN 与 Transformer 是单线替代关系。

## 同一注意力结构怎样处理文本与视觉 token

Transformer 接收的是带位置或结构信息的向量序列，不要求输入一定来自文本。文本 token 通常对应离散符号，视觉 token 可以对应图像 patch、区域或视觉编码器的中间特征；两者进入注意力层后都通过 Q、K、V 计算内容相关的聚合。

| 问题 | 文本序列 | 视觉序列 |
|---|---|---|
| 表示单元 | 子词或字符 token | patch、区域或压缩后的视觉 token |
| 结构信息 | 一维顺序、段落和因果可见范围 | 二维位置、尺度、区域或时间顺序 |
| 注意力作用 | 聚合上下文词义与依赖 | 聚合区域内容与跨区域关系 |
| 仍需额外验证 | 事实、逻辑与生成依据 | 小目标、边界、定位、深度与跨视图一致性 |

因此，“图像能够被写成 token 序列”只解决输入接口问题。它不会自动把二维位置变成精确空间几何，也不会自动建立视觉与语言的语义对应；后者分别需要几何证据和跨模态训练目标。第 7.1 节将沿这一边界进入视觉—语言对齐。

## 本章学习闭环

1. 沿主图标出张量在每一步的形状；
2. 运行自注意力与因果掩码实验；
3. 修改一个输入、维度或 Mask，保存修改前后的权重矩阵；
4. 说明变化影响了表示、匹配分数、可见范围还是聚合结果。

## 最低实践任务

运行：

```bash
python code/ch04_transformer/self_attention.py
python code/ch04_transformer/causal_mask_demo.py
```

改变一个 token 表示或 Mask 设置，比较两张注意力图。完成标准是能指出被屏蔽位置的权重如何变化，并说明输出为何随之改变。

## 代码实验

| 脚本 | 观察内容 |
|---|---|
| [`self_attention.py`](../../code/ch04_transformer/self_attention.py) | Q/K/V、权重矩阵与输出 |
| [`scaled_attention_demo.py`](../../code/ch04_transformer/scaled_attention_demo.py) | 维度、分数方差与 softmax |
| [`positional_encoding.py`](../../code/ch04_transformer/positional_encoding.py) | 不同频率的位置表示 |
| [`causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py) | 双向与因果可见范围 |
| [`graph_theory_demo.py`](../../code/ch04_transformer/graph_theory_demo.py) | 注意力矩阵的图结构视角 |

![Self Attention](/assets/ch04_self_attention.png)

*图4.1：每行表示一个 Query 对各 Key 的归一化权重。*

![Scaled Attention](/assets/ch04_scaled_attention.png)

*图4.2：缩放前后的点积分布与 softmax 权重。*

![Positional Encoding](/assets/ch04_positional_encoding.png)

*图4.3：固定正弦位置编码在位置与维度上的变化。*

![Causal Mask](/assets/ch04_causal_mask.png)

*图4.4：因果 Mask 将当前位置之后的分数屏蔽，使生成位置不能读取未来 token。*

---

**下一步：** [4.1 自注意力](01_attention.md)
