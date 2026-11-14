# 4.4 完整架构

**核心问题：** Transformer 的完整架构是什么？为什么这些组件要这样组合？

---

## 技术背景

### 核心问题

前面几节分别介绍了注意力、多头机制和位置编码。本节说明这些组件如何与逐位置 FFN、残差连接和归一化组成可训练的 block。

这一节回答三个问题：
- 为什么注意力后面还要接 FFN？
- 为什么每个子层都配残差连接和 LayerNorm？
- 为什么 Encoder、Decoder 和 Decoder-only 会分化成不同结构？

目标是把组件对应到张量操作、信息路径和训练条件。

### 关键概念

- **Transformer Block**：注意力 + FFN + 残差 + 归一化的基本计算单元
- **Residual Connection**：保留原始输入并叠加子层输出
- **LayerNorm**：对单个样本的特征维度做归一化
- **Feed-Forward Network (FFN)**：对每个 token 独立做非线性变换
- **Encoder-only / Encoder–Decoder / Decoder-only**：三种主流 Transformer 结构范式

可以把这一节理解成一张对应表：
- 注意力：token 之间如何交换信息
- FFN：单个 token 如何进一步加工
- 残差和 LayerNorm：深层训练为什么还能稳定
- Decoder-only：因果语言建模如何对应自回归生成

---

## Transformer 块

一个标准 Transformer block 可以概括为：

```text
输入
  ↓
多头自注意力
  ↓
残差连接 + 层归一化
  ↓
前馈网络（FFN）
  ↓
残差连接 + 层归一化
  ↓
输出
```

这个结构看上去像“两个子层串起来”，但每个部分都承担了不同角色：
- **注意力层**：负责在 token 之间交换信息
- **FFN 层**：负责对每个 token 做更强的非线性表示变换
- **残差连接**：负责让深层网络更容易训练
- **LayerNorm**：负责稳定数值分布和优化过程

---

## 为什么注意力后面还要接 FFN？

一种常用分工是：注意力在位置之间聚合信息，FFN 在每个位置上独立进行非线性通道变换。

### 注意力做什么？

注意力回答的是：
- 我应该从哪些位置获取信息？
- 每个位置的信息应该占多大权重？

其聚合系数由当前输入和 Mask 决定。

### FFN 做什么？

前馈网络对每个 token 的表示做独立的非线性变换：

$$
\operatorname{FFN}(\mathbf x)
=\phi(\mathbf x\mathbf W_1+\mathbf b_1)\mathbf W_2+\mathbf b_2
$$

$\phi$ 可以是 ReLU、GELU 或其他激活函数，具体选择由模型架构决定。

它的作用是：
- 在每个位置独立应用相同的非线性映射
- 在中间维度扩张后再投影回模型维度
- 与注意力的位置混合形成互补的通道变换

可以把它理解为：
- 注意力层负责“通信”
- FFN 层负责“计算”

标准 Transformer block 同时包含两者；移除或替换其中任一组件后的效果应通过消融实验判断。

---

## 为什么要用残差连接？

残差连接的形式是：

$$\mathbf y=\mathbf x+F(\mathbf x)$$

它把恒等路径与子层变换相加。

### 1. 保留原始信息通路
残差路径提供不经过当前子层非线性变换的加法通路，有助于信息和梯度传播。

### 2. 让深层网络更容易优化
残差连接缩短部分梯度路径，通常改善深层网络优化；它不能单独保证训练稳定，还需要初始化、归一化、学习率和数值精度配合。

### 3. 加法更新视角
每层输出可写成输入与子层增量之和，但不能据此假定所有层都只做小幅或单调的“渐进修正”。

---

## 为什么要用 LayerNorm？

对单个 token 的 $d$ 维表示 $\mathbf x$，LayerNorm 的形式是：

$$
\mu=\frac1d\sum_{i=1}^d x_i,
\qquad
\sigma^2=\frac1d\sum_{i=1}^d(x_i-\mu)^2,
$$

$$
\operatorname{LayerNorm}(\mathbf x)
=\boldsymbol\gamma\odot
\frac{\mathbf x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\boldsymbol\beta.
$$

它和 BatchNorm 不同，不依赖 batch 维度统计，而是对单个样本的特征维度做归一化。

$\epsilon$ 用于避免方差接近零时除零。不同 Transformer 还会采用 Pre-LN 或 Post-LN，不能仅由归一化公式判断 block 的连接顺序。统一公式见[附录 A.7](../appendix/A_math_reference.md#a7-transformer)。

### LayerNorm 的作用

#### 1. 稳定数值范围
LayerNorm 对每个 token 的特征维进行中心化和尺度归一化，再应用可学习的缩放与偏置。

#### 2. 让训练更平滑
它改变激活与梯度的尺度条件，常用于改善优化稳定性；效果还取决于放在子层之前还是之后。

#### 3. 更适合序列模型
LayerNorm 不依赖其他 batch 样本，也不要求固定序列长度，因此适用于可变长度和不同 batch 组织方式。是否采用 LayerNorm、RMSNorm 或其他归一化由具体架构决定。

所以，LayerNorm 的核心不是“提高表达能力”，而是**提高可训练性和数值稳定性**。

这和第 2 章里讲的数值问题是一脉相承的：模型越大，越需要把数值分布控制住。

---

## 为什么 Transformer 可以层层堆叠？

单层注意力只进行一次信息聚合。堆叠多个 block 后，每层都在上一层表示的基础上继续计算注意力和前馈变换，因此信息可以经过多步组合。不同层具体编码什么需要通过实验分析，不能固定解释为“低层局部、高层语义”。

---

## 三种主流 Transformer 架构

第 1、3 章中的“编码器”和“解码器”是组件角色：前者形成中间表示，后者把表示转换为目标输出。本节讨论的是这些角色在 Transformer 中的特定实现。Transformer Encoder 通常使用允许双向聚合的自注意力形成上下文化表示；Transformer Decoder 通常使用因果自注意力，并在 Encoder–Decoder 架构中通过交叉注意力读取编码器输出。

架构名称不能反向替代通用定义。Decoder-only 模型虽然没有独立的 Encoder 模块，隐藏层仍会把输入 token 逐层转换为上下文表示；其中的“Decoder”主要说明它保留了因果生成路径，并不表示它正在把某种压缩码严格还原为原始输入。

### 1. Encoder-only

```text
输入序列
  ↓
多层 Transformer 编码器
  ↓
上下文化表示
```

**特点：**
- 在双向全注意力 Mask 下，每个位置可以聚合整个输入
- 常用于分类、标注和表示学习，也可在其他训练目标下使用

**典型用途：**
- 文本分类
- 序列标注
- 表示学习

**代表模型：** BERT

---

### 2. Encoder–Decoder

```text
输入序列
  ↓
编码器：形成输入序列表示
  ↓
解码器：逐步生成输出
  ↓
输出序列
```

解码器包含两类注意力：
- **Masked Self-Attention**：只看已生成内容
- **Cross-Attention**：看编码器输出

**特点：**
- 为输入序列和输出序列设置不同的计算路径
- 通过 cross-attention 让解码器聚合编码器输出

**典型用途：**
- 机器翻译
- 摘要生成
- 图文描述

**代表模型：** 原始 Transformer、T5

---

### 3. Decoder-only

```text
已出现的 token
  ↓
Masked Self-Attention
  ↓
逐步预测下一个 token
```

**特点：**
- 只保留自回归生成路径
- 使用 causal mask，禁止看到未来 token
- 结构更统一，训练目标更简单

**典型用途：**
- next-token prediction
- 开放式文本生成
- 大语言模型预训练

**代表模型：** GPT 系列

---

## 为什么现代 LLM 大多采用 Decoder-only？

这是 Chapter 4 最重要的桥接点之一。

### 1. 与因果语言建模直接对应
Decoder-only 可直接训练 next-token prediction：给定前文，预测下一个 token。文本本身即可构造输入—目标对，但数据质量、授权和治理仍需单独处理。

### 2. 生成过程天然一致

训练时学的是“根据前文预测后文”；模型推理中的生成过程则不断追加已选 token 并继续预测。二者共享条件概率模型，但输入来源和执行过程不同。

### 3. 架构更简洁，易于规模化
相比 Encoder–Decoder，Decoder-only 不含独立编码器和 cross-attention 路径，block 类型更统一。是否更易扩展仍取决于任务、序列组织和训练系统。

### 4. 更适合开放式生成

Decoder-only 可持续追加已生成 token，适用于文本、代码和多轮对话等开放式生成。模型生成的推理文字不等同于可验证的内部推理过程。

许多现代 LLM 采用 Decoder-only，但 Encoder-only 和 Encoder–Decoder 仍用于检索、分类、翻译及条件生成等任务。这是常见工程选择，不是架构演化的唯一终点。

这也是为什么 Decoder-only 不只是一个“简化版结构”，而是和预训练目标、生成方式、扩展路径一起协同设计出来的结果。

## 完整流程示例：机器翻译 vs 语言模型

### 机器翻译（Encoder–Decoder）

```text
输入：英文句子
  ↓
编码器：形成英文输入表示
  ↓
解码器：逐个生成法文单词
  ├─ 看已生成的法文（masked self-attention）
  └─ 看英文表示（cross-attention）
  ↓
输出：法文句子
```

### 语言模型（Decoder-only）

```text
输入：已经出现的文本
  ↓
多层 masked self-attention
  ↓
预测下一个 token
  ↓
把新 token 接回输入
  ↓
继续生成
```

## 实验结果：因果掩码

为了直观看到 Decoder-only 结构与普通双向注意力的区别，本章提供了因果掩码实验：

- **代码实验：** [`code/ch04_transformer/causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py)
- **作用：** 对比双向注意力和 causal mask 如何改变每个位置可见的信息范围

![Causal Mask](/assets/ch04_causal_mask.png)

*图4.4：因果掩码把未来 Key 对应的分数设为不可用，使当前位置只能聚合当前及之前的输入表示。该约束防止 next-token 训练中的未来信息泄漏。*

**代码文件：** [`code/ch04_transformer/causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py)  
**运行方式：** `python code/ch04_transformer/causal_mask_demo.py`

---

## 本节小结

Transformer 的完整架构之所以成功，不是因为它只有 attention，而是因为它把多个关键设计拼成了一个可训练、可扩展的系统：
- 注意力负责 token 间的信息交换
- FFN 负责单个 token 的非线性加工
- 残差连接和 LayerNorm 负责深层训练稳定
- 多层堆叠重复位置混合与逐位置通道变换，具体层功能需要实验分析
- Decoder-only 则把这些能力收束到自回归生成上

所以，现代 LLM 不是“在 Transformer 上多叠几层”这么简单，而是把架构、目标函数和模型推理中的生成方式一起统一起来。

---

**下一章：** [第5章：LLM基础](../05_llm_basics/README.md)
