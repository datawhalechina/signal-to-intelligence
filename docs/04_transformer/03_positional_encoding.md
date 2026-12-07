# 4.3 位置编码

**核心问题：** 内容相同、顺序不同的输入，怎样让注意力区分它们？

把「狗／咬／人」换成「人／咬／狗」，三个词没变，谁咬谁却变了。用 [4.1 的三个输入向量](01_attention.md#three-position-aggregation)模拟这次换序：不加位置向量，每个位置都能读取全部输入。第一个内容搬到第三个位置后，它的输出只是跟着挪过去，还是数值也会变？

再给三个位置各加一个固定向量。换序时只挪动内容，位置向量留在原处；第一个内容搬到第三个位置后，就加上第三个位置的向量。比较时始终跟踪同一个内容。

<a id="序列顺序需要怎样的位置信号" name="序列顺序需要怎样的位置信号"></a>

## 输入换序时，输出会不会只跟着换行

<span id="置换输入时-自注意力输出怎样变化"></span>
<span id="相同词语换序后怎样区分句意"></span>
<span id="内容点积与顺序掩码分别提供什么"></span>

在**不含位置输入、各位置共享投影且不使用顺序相关 Mask** 的全自注意力中，交换输入行时，分数矩阵的接收行和来源列随之交换，输出也按同一顺序换行。这叫 **Permutation Equivariance（置换等变性）**：输出跟着换行，不是换序前后整张输出矩阵保持不变。

### 固定投影与输入内容，分别改变行顺序、位置向量和 Mask

三组都把 Q/K/V 投影固定为单位矩阵，只交换第一和第三个内容。对比输出时，把原输出也按相同顺序重排，让同一内容的两个输出对在一起。基线没有位置向量且全可见；另两组分别加固定位置向量、仅用因果 Mask。从仓库根目录运行：

```python
import numpy as np
from notebooks.bootstrap import load_code_module

core = load_code_module("code/ch04_transformer/attention_core.py")
position_inputs = np.array([[1., 0.], [0., 1.], [1., 1.]])
order = np.array([2, 1, 0])
permuted = position_inputs[order]
indices = np.arange(len(position_inputs))
position_features = np.column_stack((np.sin(indices), np.cos(indices)))
causal = core.causal_mask(len(position_inputs))

def attend(x, mask=None):
    output, _ = core.scaled_dot_product_attention(x, x, x, mask)
    return output

order_deltas = {}
for label, original, swapped, mask in (
    ("no position, full", position_inputs, permuted, None),
    ("fixed position vectors, full",
     position_inputs + position_features, permuted + position_features, None),
    ("no position, causal", position_inputs, permuted, causal),
):
    difference = attend(swapped, mask) - attend(original, mask)[order]
    order_deltas[label] = float(np.max(np.abs(difference)))
    print(label, ": max difference after aligning rows =", order_deltas[label])
```

第一组只换内容的排列，对齐输出行后差值约为零。第二组的位置向量留在原位置，不随内容移动；第三组把因果 Mask 固定在位置索引上，换序后每个内容可读取的历史变了。这两组在本例对齐后仍有差异。**位置向量改变参与匹配的表示；Mask 改变允许读取的来源。** 这个算例只检查前向计算是否对换序敏感，没有训练模型去理解句意。

<a id="正弦位置编码" name="正弦位置编码"></a>

## 给每个编号一组正弦与余弦分量

<span id="解决方案-位置编码"></span>
<span id="绝对编号、相对距离与正弦位置向量"></span>
<span id="绝对位置-vs-相对位置"></span>
<span id="绝对位置"></span>
<span id="相对位置"></span>
<span id="不同编码维度对应不同频率"></span>

加性编码的一种做法，是在投影 Q/K/V 之前，把位置向量加到当前 token 的嵌入上。对偶数维 $d$，按位置索引 $n$ 和分量对编号 $i$ 计算：

$$
\operatorname{PE}(n,2i)=\sin(n\omega_i),\qquad
\operatorname{PE}(n,2i+1)=\cos(n\omega_i),\qquad
\omega_i=10000^{-2i/d}.
$$

频率较高的分量随位置转得快，较低的分量转得慢。[第 1 章的傅里叶分析](../01_dsp/02_fourier.md)也是用多种频率，但它从**已有样本计算频谱系数**；这里把**位置编号代入预设函数生成向量**。

<span id="与傅里叶思想的联系"></span>
<span id="傅里叶变换"></span>
<span id="位置编码"></span>

<a id="用一个位置偏移观察正弦编码怎样变化" name="用一个位置偏移观察正弦编码怎样变化"></a>

### 看一次固定偏移怎样变换这对分量

<span id="相对偏移对应同一个二维旋转"></span>

取一对分量 $\mathbf p(n)=[\sin(\omega n),\cos(\omega n)]^{\mathsf T}$。当 $\omega=1$，位置 0、1、2 分别是 `[0, 1]`、`[0.8415, 0.5403]`、`[0.9093, -0.4161]`。从 0 到 1 与从 1 到 2 都走了一步。由和角公式：

$$
\mathbf p(n+\Delta)=
\begin{bmatrix}
\cos(\omega\Delta)&\sin(\omega\Delta)\\
-\sin(\omega\Delta)&\cos(\omega\Delta)
\end{bmatrix}\mathbf p(n).
$$

右边的矩阵只看偏移 $\Delta$，不看起点 $n$。这说明虽然向量是按**绝对编号**生成的，同一频率下，相同的**相对偏移**会带来相同的旋转。向量里有这种数值结构，和训练后的模型能否利用它，是两件事。

<a id="实验-观察位置编码的周期、范数与相似度" name="实验-观察位置编码的周期、范数与相似度"></a>

### 实验：固定间隔与改变间隔，余弦相似度有何不同？

![固定正弦位置编码的多个频率与相邻位置相似度](../../assets/ch04_positional_encoding.png)

*图 4.2：右下图比较的是所有相邻位置，间隔始终为 1，因此相似度基本不变。要比较不同间隔，查看终端从位置 0 出发的对照。*

运行 `python code/ch04_transformer/positional_encoding.py`。先核对间隔为 1 的两组相似度都约为 0.9662，再对照间隔 2、4、8 的结果。终端中前四列的 Gram 矩阵除以位置数，对角线是列的均方值，约为 0.5；这不是做了单位列范数归一化的矩阵，不能据此断言各列正交。

<span id="用不同序列长度检查模型怎样利用编码"></span>

能为更大的位置编号算出向量，不等于模型能处理更长的任务。要检查长度外推，固定模型，分别测试训练长度内外的距离判断、检索或预测准确率，并记录注意力分布和数值异常。

<a id="加性位置向量、相对偏置与-rope-怎样进入注意力" name="加性位置向量、相对偏置与-rope-怎样进入注意力"></a>

## 位置向量、相对偏置与 RoPE 加在哪一步

| 方法 | 在 4.1 的注意力流程中改哪里 | 保持内容不变时怎样检查 |
|---|---|---|
| 加性位置向量 | **投影前**，先将位置向量加到 token 嵌入上 | 把同一 token 放在不同位置，比较它投影前的输入向量 |
| 相对位置偏置 | **Q/K 点积后、softmax 前**，给原分数加距离相关项 | 固定 Q/K，只换位置间隔，看分数如何改变 |
| RoPE | **投影后、Q/K 点积前**，按各自位置旋转 Q 和 K | 固定未旋转的 Q/K，只换相对间隔，看旋转后的点积如何改变 |

位置注入给计算提供顺序或距离信号；是否允许读取某个来源仍由 Mask 决定。相对偏置与 RoPE 的进一步公式见[注意力变体选读](extensions/attention_variants.md#e4-6-注入位置信息-相对偏置与-rope)。

<span id="词序、时间先后与图像-patch-布局"></span>
<span id="位置编码在不同模态中的意义"></span>
<span id="文本"></span>
<span id="音频-时间序列"></span>
<span id="图像-transformer"></span>

文本可以用词序编号，时间信号可以用采样时刻或帧位置，图像 patch 还可以用行、列坐标。先说明一个位置代表什么，再决定给模型的是编号、距离还是空间坐标。

<span id="本节小结"></span>

**下一节：** [4.4 完整架构](04_architecture.md)
