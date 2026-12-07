<a id="第-4-章扩展-注意力机制的变体" name="第-4-章扩展-注意力机制的变体"></a>

<span id="选读-按瓶颈选择注意力变体"></span>

# 选读：注意力变体分别改变什么

缩小窗口会限制当前位置能读取哪些信息；共享 K/V 头会减少生成时要保存的键和值；FlashAttention 保留同样的注意力计算，减少中间结果的显存读写。这些方法可以组合。下面固定 Q/K/V，只改读取窗口，比较连接数和哪些位置的输出会变。

![注意力优化路线图](../../public/diagrams/ch04-attention-optimization-map.svg)

*图 E4.1：各分支标明方法改变了什么，以及需要付出的代价或核对的条件。*

<a id="e4-1-先分清五类改动" name="e4-1-先分清五类改动"></a>
<span id="先确定改的是哪一项"></span>

## 五类改动分别改变什么

| 改动维度 | 代表方法 | 主要目标 | 是否改变标准注意力的连接或结果 |
| --- | --- | --- | --- |
| 连接范围 | 局部、滑动窗口、块稀疏、全局 token | 降低长序列计算量 | 改变连接范围 |
| 数值近似 | 低秩投影、核函数近似 | 避免显式构造完整注意力矩阵 | 通常是近似计算 |
| KV 共享 | MQA、GQA | 减少解码时的 KV cache 和内存带宽 | 改变参数化方式 |
| 位置信息 | 相对位置偏置、RoPE | 让注意力分数包含顺序或相对距离 | 改变位置注入方式 |
| 执行方式 | 分块、融合算子、FlashAttention | 减少显存读写和中间结果 | 以 FlashAttention 为例，保留精确注意力目标；浮点计算可有舍入差异 |

这五类方法可以组合。例如，一个生成模型可以同时使用 RoPE、GQA 和 FlashAttention：三者分别处理位置、KV cache 和硬件执行问题。

## 只改读取范围，哪些输出跟着变

<a id="e4-3-改变连接范围-局部与稀疏注意力" name="e4-3-改变连接范围-局部与稀疏注意力"></a>

### 局部连接什么时候真的减少计算

完整自注意力让每个位置连接全部 $n$ 个位置，分数矩阵有 $n^2$ 个元素。局部或稀疏注意力只保留部分连接，例如：

- 滑动窗口：每个位置只读取附近 $w$ 个位置；
- 分块连接：先在块内计算，再通过少量跨块连接交换信息；
- 全局 token：为少数位置保留全局读写能力。

滑动窗口与 DSP 中的局部滤波都限制读取范围；区别是，窗口内的注意力权重由输入决定，不是固定的滤波系数。

若每个位置最多连接 $w$ 个位置，在头维度固定、只计算保留连接的实现中，分数与聚合计算量可按 $O(nw)$ 计。仍然先计算完整 $QK^\top$ 再加 Mask 的密集实现，分数计算仍按 $n^2$ 增长；实际速度还取决于稀疏模式与算子。

代价也很直接：没有连接的两个位置不能在这一层直接交换信息。选择稀疏模式时，应检查任务所需的远距离依赖能否通过多层传播或全局连接到达。

<a id="最低实践任务" name="最低实践任务"></a>

### 选读练习：改变读取窗口，比较连接数与输出

从仓库根目录运行下面的示例。固定零 Q/K，使可见位置权重相同，便于手算；真实模型中的 Q/K 会随输入改变。窗口大小包含当前位置，每行至少保留自身。

```python
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("ch04_core", "code/ch04_transformer/attention_core.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)

n, window = 6, 2
rows, cols = np.indices((n, n))
keeps = {
    "full": np.ones((n, n), dtype=bool),
    "causal": cols <= rows,
    "local": (cols <= rows) & (cols > rows - window),
}
q = k = np.zeros((n, 2))
v = np.arange(1, n + 1, dtype=float)[:, None]
changed_v = v.copy()
changed_v[0, 0] += 12
records = {}
for name, keep in keeps.items():
    mask = np.where(keep, 0.0, -np.inf)
    output, weights = core.scaled_dot_product_attention(q, k, v, mask)
    changed, _ = core.scaled_dot_product_attention(q, k, changed_v, mask)
    records[name] = {"output": output, "weights": weights,
                     "changed": changed, "connections": int(keep.sum())}
    print(name, int(keep.sum()), output.ravel(), (changed - output).ravel())
```

预期连接数分别为 36、21、11。局部窗口输出为 `[1, 1.5, 2.5, 3.5, 4.5, 5.5]`；仅改变来源 0 的 Value 后，局部窗口只有位置 0、1 的输出变化。因果版本保留了更早的历史，因此后续位置仍能接收到该变化。

把窗口改为 1，再改为 6，保存连接数、权重行和输出差异，说明读取范围与均值结果怎样变化。这段代码仍分配并计算密集矩阵，只验证信息可达性；速度、KV cache 与 FlashAttention 内核不在该实验的测量范围中。

## 不靠删边，还能改哪些计算

<a id="e4-2-相似度与掩码" name="e4-2-相似度与掩码"></a>

### 换分数函数可以不动连接

[4.1](../01_attention.md)给出缩放点积、softmax 与值聚合。改变分数函数时，可见连接可以保持不变；改变 Mask 时，即使分数函数不变，可读取的来源也会变化。

例如，加法与双线性分数分别写为：

$$
\begin{aligned}
s_{\mathrm{add}}(q,k)&=w_s^\top\tanh(W_q q+W_k k),\\
s_{\mathrm{bilinear}}(q,k)&=q^\top Wk.
\end{aligned}
$$

其中 $q,k$ 为列向量；加法分数中的 $W_q,W_k$ 映射到相同维度，$w_s$ 将结果映射为标量；双线性分数中的 $W$ 连接查询与键的维度。比较它们时，需同时考虑参数量、矩阵执行与任务结果。

<a id="e4-4-近似注意力-低秩与核方法" name="e4-4-近似注意力-低秩与核方法"></a>

### 低秩与核方法怎样近似聚合

另一条路线是不删除连接，而是近似注意力计算。例如：

- 低秩方法把序列维投影到更小的维度；
- 核方法改写或近似 softmax 相似度，使计算顺序可以重排。

这些方法的复杂度取决于投影维度、特征数和具体实现，不能统一写成无条件的 $O(n)$。近似误差也可能随序列长度、数据分布和任务变化，因此至少要同时比较：任务指标、峰值显存、吞吐量和目标长度下的稳定性。

<a id="e4-5-改变-kv-共享-mha、gqa-与-mqa" name="e4-5-改变-kv-共享-mha、gqa-与-mqa"></a>

### KV 共享影响缓存而不是读取范围

设查询头数为 $h_q$，键值头数为 $h_{kv}$：

- 多头注意力（MHA）：通常 $h_{kv}=h_q$；
- 分组查询注意力（GQA）：$1<h_{kv}<h_q$；
- 多查询注意力（MQA）：$h_{kv}=1$。

多个查询头共享同一组键和值，可以减少自回归解码时需要保存和读取的 KV cache。若其他维度不变，KV cache 中键和值的规模会大致按 $h_{kv}/h_q$ 缩减；这不等于整个模型参数量按同样比例缩减。

共享越多，缓存越小，但模型表达和训练结果是否保持，需要通过目标任务验证。GQA 提供的是共享粒度的中间选项，不保证在所有模型上都优于 MHA 或 MQA。

<a id="e4-6-注入位置信息-相对偏置与-rope" name="e4-6-注入位置信息-相对偏置与-rope"></a>

### 相对偏置和 RoPE 分别改分数还是向量

不同的位置注入点已在 [4.3](../03_positional_encoding.md#加性位置向量、相对偏置与-rope-怎样进入注意力)对照过。这里看两种实现如何让分数依赖相对间隔。相对偏置把距离相关项直接加入分数：

$$
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}+b(i-j).
$$

RoPE 在点积前旋转查询与键的成对分量，二维旋转基础与位置注入步骤见 [4.3](../03_positional_encoding.md)。对一个分量对，令 $R_m$ 表示角度为 $m\theta$ 的正交旋转，则 $R_m^\top R_n=R_{n-m}$，所以 $(R_mq)^\top(R_nk)=q^\top R_{n-m}k$，点积含有相对位移。比较相对偏置与 RoPE 时，记录修改的是分数项还是 Q/K 表示，并分别测试训练长度内外的距离任务。位置注入不负责删除连接，也不直接缩减 KV 头数。

<a id="e4-7-优化执行-flashattention" name="e4-7-优化执行-flashattention"></a>

### FlashAttention 改变执行顺序与内存搬运

普通实现可能把完整分数矩阵和 softmax 中间结果反复写入显存。FlashAttention 通过分块计算、在线 softmax 和算子融合，减少高带宽显存与片上存储之间的数据搬运。

它保留精确注意力目标，通过改变执行顺序减少搬运；浮点求和顺序可能造成舍入差异，不属于低秩或核近似。[原论文](https://arxiv.org/abs/2205.14135)说明了这一 IO 优化路线。加速比例需在目标硬件、长度、精度和掩码下实测。

<a id="e4-8-如何选择" name="e4-8-如何选择"></a>

## 选好改动后，怎样验证是否解决瓶颈

比较方案时固定模型规模、输入长度、批量大小和精度，至少记录任务指标、峰值显存、训练吞吐和解码延迟。只有这些条件一致，“更快”或“更省”才有可比性。

## 延伸阅读

- Vaswani et al., *Attention Is All You Need*：缩放点积注意力与多头注意力。
- Shaw et al., *Self-Attention with Relative Position Representations*：相对位置表示。
- Su et al., *RoFormer*：旋转位置编码。
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*：MQA。
- Dao et al., *FlashAttention*：面向 IO 的精确注意力实现。

---

**返回：** [第 4 章：Transformer 详解](../README.md)
