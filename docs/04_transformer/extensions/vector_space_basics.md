<a id="专题-投影、范数与注意力分数怎样联系" name="专题-投影、范数与注意力分数怎样联系"></a>

# 选读：投影、范数与注意力分数怎样联系

**前置阅读：** [4.1 的 Q/K/V](../01_attention.md#为什么需要-q-k-v)。当几个来源都能读取时，放大整个 Query 会不会让权重更集中？如果只改某个 Value，输出会变多少？这两个对照回答的是匹配与取回内容各自怎样受影响。

<a id="为什么需要理解向量空间" name="为什么需要理解向量空间"></a>

## 同方向的 Query，为什么缩放后权重也会变

取行向量 x=(1,2)，令 Wq=diag(2,1)、Wk=I，得到 q=(2,2)、k=(1,2)。两者点积为 6，余弦为 6/√40。把 q 乘以 2，点积变为 12，余弦不变；标准点积注意力不等同于余弦相似度。[附录 A](../../appendix/A_math_reference.md)可查点积、范数和余弦定义。这里的“投影”指线性映射，不要求是几何上的正交投影。

<a id="用一次投影分清坐标变化与匹配变化" name="用一次投影分清坐标变化与匹配变化"></a>

## 对照实验：只改 Query 的尺度，再只改 Value

<span id="实践建议"></span>
<span id="向量空间的性质检查"></span>
<span id="常见问题"></span>
<span id="_2-注意力计算中的内积"></span>
<span id="_3-值的加权求和"></span>

从仓库根目录运行。第一组用同一个非零 Query 匹配两个来源；第二组只缩放 Query；第三组恢复原 Query，只改变第一个来源传出的值。

```python
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("ch04_core", "code/ch04_transformer/attention_core.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)
scaled_dot_product_attention = core.scaled_dot_product_attention

q = np.array([[2.0, 2.0]])
k = np.array([[1.0, 2.0], [2.0, 0.0]])
v = np.array([[1.0], [4.0]])
dot = (q @ k.T)[0]
cosine = dot / (np.linalg.norm(q) * np.linalg.norm(k, axis=1))
scaled_cosine = (2 * q @ k.T)[0] / (
    np.linalg.norm(2 * q) * np.linalg.norm(k, axis=1)
)
output, weights = scaled_dot_product_attention(q, k, v)
scaled_output, scaled_weights = scaled_dot_product_attention(2 * q, k, v)
changed_v = v.copy()
changed_v[0, 0] += 3
value_output, value_weights = scaled_dot_product_attention(q, k, changed_v)
assert np.allclose(cosine, scaled_cosine)
assert not np.allclose(weights, scaled_weights)
assert np.allclose(weights, value_weights)
assert np.allclose(value_output - output, 3 * weights[:, :1])
print("点积与余弦", dot, cosine)
print("缩放前后权重", weights, scaled_weights)
print("原始、缩放 Q、改变 Value 的输出", output, scaled_output, value_output)
```

点积为 (6,4)。Q 的正比例缩放保持夹角，却扩大两个分数的间隔，使本例权重更集中；当各分数相等时则不会出现这种变化。改变 Value 保持权重不变，输出增量恰好等于该来源权重乘以消息增量。

**选读练习：** 再把 Query 缩放倍数从 2 改成 0.5，比较两个来源的权重差怎样变化。恢复原 Query 后只改变一个 Value，用「该来源的权重 × Value 的增量」预测输出会变多少，再用代码核对。

<a id="向量空间在-transformer-中的应用" name="向量空间在-transformer-中的应用"></a>

## 点积分数和二维图各能支持什么判断

<span id="_1-嵌入空间"></span>
<span id="_4-多头注意力中的投影坐标"></span>
<span id="_5-嵌入空间的几何性质"></span>
<span id="向量空间的可视化"></span>
<span id="自包含的二维投影示例"></span>
<span id="相似度矩阵"></span>
<span id="关键要点"></span>
<span id="与后续章节的连接"></span>

解释模型表示之间的距离时，先记录它来自哪个表示层、是否归一化。若二维散点图上两点重叠，再核对原空间距离：丢弃的维度里可能仍有差异。投影计算见 [1.8 的 PCA 与 SVD](../../01_dsp/08_matrix_decomposition.md)，检索质量用 [7.1 的配对排名](../../07_multimodal_llm/01_vision_language.md)评价。

[4.2](../02_multihead.md)中，不同头的映射不要求正交或独立。想知道两个头是否可互相替代，需要比较受控移除后的任务表现，而不只比较它们的二维投影。

**返回：** [第 4 章](../README.md)
