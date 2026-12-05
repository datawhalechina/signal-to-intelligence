# 4.4 完整架构

**核心问题：** Transformer 的完整架构是什么？为什么这些组件要这样组合？

---

## 注意力、FFN、残差与归一化怎样组成一层

### 一层怎样同时处理位置交互与通道变换

前面几节分别介绍了注意力、多头机制和位置编码。本节说明这些组件如何与逐位置 FFN、残差连接和归一化组成可训练的 block。

这一节回答三个问题：
- 为什么注意力后面还要接 FFN？
- 为什么每个子层都配残差连接和 LayerNorm？
- 为什么 Encoder、Decoder 和 Decoder-only 会分化成不同结构？

目标是把组件对应到张量操作、信息路径和训练条件。

### Block 组件与三种编码器—解码器架构

- **Transformer Block**：注意力 + FFN + 残差 + 归一化的基本计算单元
- **Residual Connection**：保留原始输入并叠加子层输出
- **LayerNorm**：对单个样本的特征维度做归一化
- **Feed-Forward Network (FFN)**：对每个 token 独立做非线性变换
- **Encoder-only / Encoder–Decoder / Decoder-only**：三种Transformer结构

可以把这一节理解成一张对应表：
- 注意力：token 之间如何交换信息
- FFN：单个 token 如何进一步加工
- 残差和 LayerNorm：深层训练为什么还能稳定
- Decoder-only：因果语言建模如何对应自回归生成

---

## Transformer block 的子层连接与计算顺序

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

### 注意力在序列位置之间聚合信息

注意力回答的是：
- 我应该从哪些位置获取信息？
- 每个位置的信息应该占多大权重？

其聚合系数由当前输入和 Mask 决定。

### FFN 对每个位置进行非线性通道变换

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
残差连接缩短部分梯度路径，通常改善深层网络优化；训练效果还受初始化、归一化、学习率和数值精度影响。

### 3. 加法更新视角
每层将子层输出加到输入上，增量的大小和方向由当前参数与输入决定。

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

$\epsilon$用于避免方差接近零时除零。Pre-LN把归一化放在子层之前，Post-LN放在残差相加之后；阅读具体架构时，分别核对归一化公式与连接位置。统一公式见[附录 A.7](../appendix/A_math_reference.md#a-7-transformer)。

### 按 token 归一化怎样影响激活与训练

#### 1. 特征维中心化与尺度归一化
LayerNorm 对每个 token 的特征维进行中心化和尺度归一化，再应用可学习的缩放与偏置。

#### 2. 归一化位置影响激活与梯度尺度
它改变激活与梯度的尺度条件，常用于改善优化稳定性；效果还取决于放在子层之前还是之后。

#### 3. 单 token 计算适应可变序列长度
LayerNorm 不依赖其他 batch 样本，也不要求固定序列长度，因此适用于可变长度和不同 batch 组织方式。是否采用 LayerNorm、RMSNorm 或其他归一化由具体架构决定。

观察其作用时，可以比较归一化前后的激活尺度、梯度和训练曲线，对应第 2 章的数值稳定性分析。

---

## 为什么 Transformer 可以层层堆叠？

单层注意力进行一次跨位置聚合。堆叠多个block后，每层继续对上一层表示计算注意力和前馈变换，使信息经过多步组合。可比较各层的响应、表示或探测任务结果，分析它们保留了哪些信息。

---

## 三种主流 Transformer 架构

第 1、3 章中的“编码器”和“解码器”是组件角色：前者形成中间表示，后者把表示转换为目标输出。本节讨论的是这些角色在 Transformer 中的特定实现。Transformer Encoder 通常使用允许双向聚合的自注意力形成上下文化表示；Transformer Decoder 通常使用因果自注意力，并在 Encoder–Decoder 架构中通过交叉注意力读取编码器输出。

Decoder-only模型用同一堆叠结构把输入token转换为上下文表示，并逐步预测后继token。这里的“Decoder”指因果生成结构；自动编码器中的解码器则以重建输入为目标。阅读名称时，应结合组件的输入、输出与训练目标。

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

这里把因果注意力的可见前缀，与第 5 章的下一 token 训练目标和逐步生成连接起来。

### 1. 与因果语言建模直接对应
Decoder-only 可直接训练 next-token prediction：给定前文，预测下一个 token。文本本身即可构造输入—目标对，但数据质量、授权和治理仍需单独处理。

### 2. 生成过程天然一致

训练时学的是“根据前文预测后文”；模型推理中的生成过程则不断追加已选 token 并继续预测。二者共享条件概率模型，但输入来源和执行过程不同。

### 3. 架构更简洁，易于规模化
相比 Encoder–Decoder，Decoder-only 不含独立编码器和 cross-attention 路径，block 类型更统一。是否更易扩展仍取决于任务、序列组织和训练系统。

### 4. 更适合开放式生成

Decoder-only 可持续追加已生成 token，适用于文本、代码和多轮对话等开放式生成。模型生成的推理文字不等同于可验证的内部推理过程。

许多LLM采用Decoder-only逐步生成文本；Encoder-only常用于检索和分类，Encoder–Decoder常用于翻译与条件生成。选择时先看任务需要双向表示、因果生成，还是独立的条件编码与解码。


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

## 实验：比较双向与因果注意力的可见位置

为了直观看到 Decoder-only 结构与普通双向注意力的区别，本章提供了因果掩码实验：

- **代码实验：** [`code/ch04_transformer/causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py)
- **作用：** 对比双向注意力和 causal mask 如何改变每个位置可见的信息范围

![Causal Mask](/assets/ch04_causal_mask.png)

*图4.4：因果掩码把未来 Key 对应的分数设为不可用，使当前位置只能聚合当前及之前的输入表示。该约束防止 next-token 训练中的未来信息泄漏。*

**代码文件：** [`code/ch04_transformer/causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py)  
**运行方式：** `python code/ch04_transformer/causal_mask_demo.py`

---

## 同一注意力结构怎样处理文本与视觉 token

注意力层接收带位置或结构信息的向量序列。文本 token 通常对应离散符号，视觉 token 可对应 patch、区域或编码器特征；二者都通过 Q/K/V 计算内容相关聚合。

| 比较项 | 文本 | 视觉 |
|---|---|---|
| 表示单元 | 子词或字符 | patch、区域或压缩特征 |
| 位置结构 | 一维词序与因果可见范围 | 二维坐标、尺度与图像或帧顺序 |
| 输出检查 | 预测概率、事实与任务结果 | 类别、区域、文字或空间误差 |

图像与文本之间的对应关系需要相应训练或接口，而深度、位姿和跨视图一致性另需空间观测与评价。第 7.1 节继续解释图文对齐。

## 本节小结

先查看[第 5 章的训练与生成关系图](../05_llm_basics/README.md)：上下文表示经词表输出层成为下一 token 分布，再分别进入训练损失和生成选择。这补齐了从本章 block 结构到语言模型任务的连接。

要把本章的注意力计算接到训练目标，可运行 [5.1 微型语言模型](../05_llm_basics/01_pretraining.md#tiny-attention-lm)。同一输入的 Q/K/V、Mask、聚合输出、残差表示、词表 logits、交叉熵与一次参数更新都保存为可核对记录；该实验省略 FFN 和归一化，不代表完整 block 的训练实现。

Transformer block 中各组件的作用是：
- 注意力负责 token 间的信息交换
- FFN 负责单个 token 的非线性加工
- 残差连接提供加法通路，LayerNorm调整特征尺度，共同影响优化条件
- 多层堆叠重复位置混合与逐位置通道变换，具体层功能需要实验分析
- Decoder-only 则把这些能力收束到自回归生成上

第 5 章在这些组件后接词表输出层，用下一 token 目标训练参数，并通过逐步预测生成文本。

---

**下一章：** [第5章：LLM基础](../05_llm_basics/README.md)
