# 专题：投影、范数与注意力分数怎样联系

**前置阅读：** [4.1 自注意力](../01_attention.md)。本页固定合成向量，比较改变 Q/K 与改变 Value 的不同结果；内积、范数和余弦定义查[附录 A](../../appendix/A_math_reference.md)。

## 用数值变化区分尺度与方向 {#为什么需要理解向量空间}

取行向量 x=(1,2)，令 Wq=diag(2,1)、Wk=I，得到 q=(2,2)、k=(1,2)。点积为 6，范数为 √8、√5，余弦为 6/√40。把 q 乘以 2，点积变为 12，余弦不变；标准点积注意力不等同于余弦相似度。

## 用一次投影分清坐标变化与匹配变化

这里的“投影”指可学习线性映射，通常不要求满足正交投影的幂等性。Q/K 改变匹配坐标，Value 改变被聚合的内容。下面从仓库根目录运行示例，复用 [4.1](../01_attention.md)的计算，不训练参数。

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

## 匹配坐标与嵌入距离分别能说明什么 {#向量空间在-transformer-中的应用}

<span id="_1-嵌入空间"></span>
<span id="_2-注意力计算中的内积"></span>
<span id="_3-值的加权求和"></span>
<span id="_4-多头注意力中的投影坐标"></span>
<span id="_5-嵌入空间的几何性质"></span>

token 的输入嵌入与经过上下文计算的表示不同。距离的解释需要注明表示层、归一化方式和训练目标；点积更大本身不证明语义更接近。

多头机制见 [4.2](../02_multihead.md)。不同头的映射不要求正交或独立；判断头间冗余需要比较权重、输出及受控移除后的任务指标。

## 二维图怎样丢失原表示中的距离 {#向量空间的可视化}

<span id="自包含的二维投影示例"></span>
<span id="相似度矩阵"></span>

PCA 与 SVD 的计算见 [1.8](../../01_dsp/08_matrix_decomposition.md)。二维散点图只展示投影后的坐标；图上重叠的两点在被丢弃维度仍可能不同。查看模型表示时，同时保存原空间距离和投影误差，用独立检索结果评价匹配质量。

## 固定数据，只改一个映射或消息 {#实践建议}

<span id="向量空间的性质检查"></span>
<span id="常见问题"></span>

最低实践：保存示例的点积、余弦、权重与三组输出，将 Q 缩放倍数从 2 改成 0.5，再恢复 Q，单独改变一个 Value。解释哪次改动影响匹配，哪次只影响消息内容。余弦计算要求向量非零；本例的输入满足这一条件。

表示范数增大、余弦集中或头输出相似都只是观测现象。需要定位训练问题时，先按层统计并保存样本，再分别检查初始化、归一化、梯度与目标；不能由单个现象直接指定学习率或修复方法。

## 从数值对照回到注意力与检索 {#关键要点}

本例说明尺度、方向和消息内容可分别变化，没有学习语义表示。接回 [4.1](../01_attention.md)检查完整 Q/K/V，接回 [7.1](../../07_multimodal_llm/01_vision_language.md)比较按训练目标形成的跨模态匹配。

<span id="与后续章节的连接"></span>

**返回：** [第 4 章](../README.md)
