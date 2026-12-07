# 4.4 完整架构

**核心问题：** 4.1 已经算出一行注意力输出，为什么它还不是一层 Transformer 的输出？

沿用 [4.1 的三个输入向量](01_attention.md#three-position-aggregation)，这次跟踪中间一行（位置 1）。在因果注意力里，它可以从位置 0 和自己取信息，看不到后面的位置 2。取回的结果加到位置 1 原来的向量上，这就是第一次残差相加。接着，前馈网络（FFN）只处理相加后的这一行，计算一次特征更新，再加回这一行。出去的仍是位置 1 的向量，可以交给下一层。

归一化可以放在子层计算之前，也可以放在残差相加之后。下面先看两种放法在同一条计算路径上差在哪，再看编码器、解码器怎样改变注意力的读取范围。第 5 章才接上词表输出层，用这些向量预测下一词元。

<a id="注意力、ffn、残差与归一化怎样组成一层" name="注意力、ffn、残差与归一化怎样组成一层"></a>

## 沿输入计算一个 Transformer Block

<span id="一层怎样同时处理位置交互与通道变换"></span>
<span id="block-组件与三种编码器—解码器架构"></span>
<span id="transformer-block-的子层连接与计算顺序"></span>

输入 $X$ 有 $n$ 行，每行是一个位置的 $d$ 个特征。注意力跨行取信息，FFN 则用同一组权重分别更新各行。两个子层各有一次残差相加，输出仍为 $n\times d$。

| 计算到哪里 | Pre-Norm：先归一化再计算子层 | Post-Norm：相加之后再归一化 |
| --- | --- | --- |
| 注意力及其残差 | $H=X+\operatorname{Attn}(\operatorname{Norm}_1(X))$ | $H=\operatorname{Norm}_1(X+\operatorname{Attn}(X))$ |
| FFN 及其残差 | $Y=H+\operatorname{FFN}(\operatorname{Norm}_2(H))$ | $Y=\operatorname{Norm}_2(H+\operatorname{FFN}(H))$ |

看表的第一行：Pre-Norm 把原来的 $X$ 直接送到加号，只在注意力分支上归一化；Post-Norm 则把相加后的整个结果归一化。第二行对 $H$ 做同样的比较。两处归一化各有自己的参数，调整的是每个位置内部的特征。

Pre-Norm 和 Post-Norm 说的是**放在哪里**；LayerNorm 和 RMSNorm 说的是**怎样计算**。Pre-Norm 在 Decoder-only 语言模型中很常见：[Llama 3](https://github.com/meta-llama/llama3/blob/main/llama/model.py#L1154)和 [Qwen2.5 的稠密模型](https://arxiv.org/html/2412.15115v1#S2)在子层前用 RMSNorm，按均方根缩放，不减均值。[原版 Transformer](https://arxiv.org/html/1706.03762#S3.SS1)用的是 Post-LN，也就是在相加后做 LayerNorm。

<a id="three-position-block" name="three-position-block"></a>

### 实验：跟踪位置 1 经过一整层后的变化

这个实验复算表格右列的 Post-LN。把 [4.1 的三个向量](01_attention.md#three-position-aggregation)直接当作 Block 输入，以便沿用同一组位置。这里用一个因果注意力头，Q/K/V 投影固定为单位矩阵；输出投影和 FFN 权重给定。LayerNorm 使用 $\gamma=1,\beta=0$。从仓库根目录运行：

```python
import numpy as np
from notebooks.bootstrap import load_code_module

core = load_code_module("code/ch04_transformer/attention_core.py")
block_input = np.array([[1., 0.], [0., 1.], [1., 1.]])
mask = core.causal_mask(len(block_input))
w_out = np.array([[1., 0.5], [0., 1.]])
w1 = np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]])
w2 = np.array([[1., 0.], [0., 0.5], [0., 0.5], [0.25, 0.]])

def ffn(h):
    return core.feed_forward_network(h, w1, np.zeros(4), w2, np.zeros(2))

def trace_block(x):
    aggregated, weights = core.scaled_dot_product_attention(x, x, x, mask)
    attention_output = aggregated @ w_out
    attention_residual = x + attention_output
    h = core.layer_norm(attention_residual)
    ffn_output = ffn(h)
    ffn_residual = h + ffn_output
    return {
        "weights": weights,
        "attention": attention_output,
        "attention_residual": attention_residual,
        "h": h,
        "ffn": ffn_output,
        "ffn_residual": ffn_residual,
        "output": core.layer_norm(ffn_residual),
    }

trace = trace_block(block_input)
for name, array in trace.items():
    print(name, array.shape, "位置 1:", array[1].round(4))

changed_past = block_input.copy()
changed_past[0] = [0., 2.]
print("改位置 0 后，位置 1 的注意力输出差：",
      (trace_block(changed_past)["attention"][1] - trace["attention"][1]).round(4))

changed_h = trace["h"].copy()
changed_h[0, 0] += 0.5
print("只改 FFN 输入的第 0 行，各行输出差：",
      (ffn(changed_h) - trace["ffn"]).round(4))
```

先看两次改动的结果。改 Block 输入的位置 0，位置 1 的注意力输出也会变化；只改 FFN 输入的第 0 行，第 1 行的 FFN 输出不变。前一次说明注意力会跨位置取信息，后一次说明 FFN 只更新当前行。整层的输出仍是三行、每行两个特征。

再跟位置 1 核对两次相加。它给未来位置 2 的权重为零；输出投影后的注意力向量约为 `[0.3302, 0.8349]`，加回原输入 `[0, 1]` 后做第一次归一化。得到的这一行约为 `h=[-1, 1]`。FFN 在行内做 **2 → 4 → 2** 的变换，得到 `ffn=[0, 1]`，第二次相加得到 `ffn_residual`，约为 `[-1, 2]`。

本例只有两个特征，两次归一化的结果都约为 `[-1, 1]`，所以要看 FFN 的影响，应比较第二次归一化之前的记录。这个算例只计算上下文向量，没有词表预测或参数更新。

### 注意力混合位置，FFN 改变特征通道

<span id="为什么注意力后面还要接-ffn"></span>
<span id="注意力在序列位置之间聚合信息"></span>
<span id="ffn-对每个位置进行非线性通道变换"></span>

改变一个可见位置的输入，注意力可能让多个位置的输出一起改变。FFN 接在注意力之后：固定它接收的表示，只改其中一行，则 FFN 不会因此改变别的行。

前馈网络对每个 token 的表示做独立的非线性变换：

$$
\operatorname{FFN}(\mathbf x)
=\phi(\mathbf x\mathbf W_1+\mathbf b_1)\mathbf W_2+\mathbf b_2
$$

$\phi$ 可以是 ReLU、GELU 或其他激活函数，具体选择由模型架构决定。

在常见实现里，第一层映射扩展中间通道，第二层再投影回模型维度，以便与子层输入相加。

### 残差增加一条加法通路

<span id="为什么要用残差连接"></span>
<span id="_1-保留原始信息通路"></span>
<span id="_2-让深层网络更容易优化"></span>
<span id="_3-加法更新视角"></span>

残差把子层输入与输出相加：$\mathbf y=\mathbf x+F(\mathbf x)$。原输入可沿加法通路传递，不必经过当前子层的变换；增量的大小和方向由当前参数与输入决定。这也为梯度提供一条较短的路径，实际训练还受初始化、归一化和学习率影响。

### LayerNorm 在每行调整尺度

<span id="为什么要用-layernorm"></span>
<span id="按-token-归一化怎样影响激活与训练"></span>
<span id="_1-特征维中心化与尺度归一化"></span>
<span id="_2-归一化位置影响激活与梯度尺度"></span>
<span id="_3-单-token-计算适应可变序列长度"></span>
<span id="为什么-transformer-可以层层堆叠"></span>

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

均值和方差取自同一 token 的 $d$ 个特征，不依赖其他 token 或其他批次样本；再用可学习的 $\boldsymbol\gamma$ 和 $\boldsymbol\beta$ 缩放和平移。

$\epsilon$ 用于避免方差接近零时除零。由上面的公式可以看到，Pre-LN 和 Post-LN 可以使用同一种 LayerNorm；改变的是它接收的向量。一次前向计算能看到输出不同，要比较这种放法对训练的影响，则需要记录梯度或训练曲线。统一公式见[附录 A.7](../appendix/A_math_reference.md#a-7-transformer)。

<a id="三种主流-transformer-架构" name="三种主流-transformer-架构"></a>

## 三种架构读取哪些位置

<span id="_1-encoder-only"></span>
<span id="_2-encoder–decoder"></span>
<span id="_3-decoder-only"></span>
<span id="为什么现代-llm-大多采用-decoder-only"></span>
<span id="_1-与因果语言建模直接对应"></span>
<span id="_2-生成过程天然一致"></span>
<span id="_3-架构更简洁-易于规模化"></span>
<span id="_4-更适合开放式生成"></span>

第 1、3 章的「编码器」和「解码器」描述组件角色：形成表示，或把表示转换成目标输出。下面比较的是这些角色在 Transformer 中的具体实现，重点看每条路径能读取什么。

| 架构 | 读取范围与计算路径 | 常见用途和例子 |
|---|---|---|
| Encoder-only | 在双向全注意力下读取输入序列的全部位置，形成上下文化表示 | 分类、标注、检索编码；如 BERT |
| Encoder–Decoder | 编码器处理源序列；解码器用因果自注意力读取已知的目标前缀，并经交叉注意力读取源表示 | 翻译、摘要等条件生成；如 T5 |
| Decoder-only | 同一堆叠处理前缀，用因果 Mask 限制每个位置只能读取自身及左侧 | 下一 token 预测与自回归生成；如 GPT 系列 |

<span id="完整流程示例-机器翻译-vs-语言模型"></span>
<span id="机器翻译-encoder–decoder"></span>
<span id="语言模型-decoder-only"></span>

以翻译和文本续写作对照。翻译时，生成下一个法文 token，既读取法文前缀，也读取英文源句的编码结果。续写时，下一 token 只依赖当前前缀，选出新 token 后把它追加到同一个序列继续预测。Decoder-only 没有独立的源序列编码路径；这里的“Decoder”指因果生成结构，与自动编码器的重建解码器角色不同。

<a id="representation-to-token" name="representation-to-token"></a>

## 上下文向量怎样接上词表输出层

上面的三位置实验得到三个上下文向量，每个有两个特征。Block 到这里已经算完。要预测下一词元，还要把这个向量交给词表输出层。读下面这三行时，留意每个数字是在数来源、特征，还是词元。

| 当前记录 | 分量对应什么 | 下一步用它做什么 |
|---|---|---|
| 一行注意力权重 | 可读取的来源位置 | 加权聚合 Value |
| 一个上下文向量 | 模型的特征通道 | 交给下一层或任务输出头 |
| 一行词表概率（接上输出层后） | 词表中的词元 | 对照真实后继计算损失，或选出一个词元 |

<span id="本节小结"></span>

**下一步：** [5.1 从三个词元算出词表概率](../05_llm_basics/01_pretraining.md#prefix-hidden-to-vocabulary)。5.1 用教学模型 `TinyAttentionLM` 从文本重新计算上下文向量，可以直接运行，不用传入 4.4 的输出数组。

## 按需查阅：可见范围与视觉 token

<a id="实验-比较双向与因果注意力的可见位置" name="实验-比较双向与因果注意力的可见位置"></a>

### 比较双向与因果注意力的可见位置

下面固定输入与投影，只切换掩码，比较同一个 Query 行的可见 Key。这个实验只计算注意力。

![Causal Mask](../../assets/ch04_causal_mask.png)

*图4.4：因果掩码把未来 Key 对应的分数设为不可用，使当前位置只能聚合当前及之前的输入表示。该约束防止 next-token 训练中的未来信息泄漏。*

运行 [`causal_mask_demo.py`](../../code/ch04_transformer/causal_mask_demo.py)：`python code/ch04_transformer/causal_mask_demo.py`。

<a id="同一注意力结构怎样处理文本与视觉-token" name="同一注意力结构怎样处理文本与视觉-token"></a>

### 同一注意力结构怎样处理文本与视觉 token

注意力层接收带位置或结构信息的向量序列。文本 token 通常对应离散符号，视觉 token 可对应 patch、区域或编码器特征；二者都通过 Q/K/V 计算内容相关聚合。

| 比较项 | 文本 | 视觉 |
|---|---|---|
| 表示单元 | 子词或字符 | patch、区域或压缩特征 |
| 位置结构 | 一维词序与因果可见范围 | 二维坐标、尺度与图像或帧顺序 |
| 输出检查 | 预测概率、事实与任务结果 | 类别、区域、文字或空间误差 |

图像与文本之间的对应关系需要相应训练或接口，而深度、位姿和跨视图一致性另需空间观测与评价。第 7.1 节继续解释图文对齐。
