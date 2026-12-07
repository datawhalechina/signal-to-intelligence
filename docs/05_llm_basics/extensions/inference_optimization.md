# 选读：生成时哪些计算可以复用

**所属章节：** [第 5 章：LLM 基础](../README.md)

如果已经看过 [5.1 的逐步生成](../01_pretraining.md#check-loss-and-generation)，可直接做[缓存与重算对照](#实验-逐步追加-k-v-与完整重算核对输出)。固定输入、位置和投影，比较每次追加后最后位置的注意力输出；再改写一个历史输入，看旧缓存什么时候失效。这里核对的是一层注意力的输出一致性，速度和内存要另做测量。

---

<a id="prefill-与-decode" name="prefill-与-decode"></a>

## 哪些历史计算可以像流式处理那样保留

处理连续信号时，可以保存历史样本或递推状态，避免每次从头处理。自回归生成也有可复用状态，但注意力的新位置仍需读取可见历史；它不等于固定阶数的滤波递推。

自回归模型推理通常分为两个阶段：

```text
Prefill：一次处理输入 token，建立各层状态
Decode：每次生成一个 token，并重复读取模型权重与历史状态
```

[5.1 的 `TinyAttentionLM`](../01_pretraining.md#tiny-attention-lm) 每生成一个词元，就用增长后的前缀完整算一遍。实际推理可以复用历史 K/V，减少重复计算；运行瓶颈、指标和测量方法见 [8.2](../../08_llm_engineering/02_inference_optimization.md)。

<a id="kv-cache" name="kv-cache"></a>

## 固定因果前缀后，历史 K/V 为什么不变

如果每一步都重新计算全部历史 token 的 Key 和 Value，会产生重复工作。KV cache 保存各层历史 K/V，新 token 只计算自己的投影，再与缓存交互。

在因果自注意力中，固定权重后，历史位置的输出不依赖未来 token，因此历史 K/V 可以保留。新位置仍要与可见历史计算注意力，缓存不是跳过全部上下文计算。缓存量公式、KV 头共享与并发开销统一见 [8.2](../../08_llm_engineering/02_inference_optimization.md)。

检查复用是否正确时，固定权重、位置、Mask 和数值精度，对同一前缀比较“完整重算”与“缓存增量”产生的最后位置 logits。第 5.1 节默认脚本只有完整重算路径，不能把其运行时间当成缓存加速结果。

## 实验：逐步追加 K/V，与完整重算核对输出

从仓库根目录运行。下面另用一层注意力做对照，不调用 `TinyAttentionLM`。固定输入、投影和绝对位置偏移，每步保存新位置的 K/V，对照缓存增量与完整重算得到的注意力输出。这里没有词表层，也不测加速比。

```python
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("ch04_core", "code/ch04_transformer/attention_core.py")
core = module_from_spec(spec)
spec.loader.exec_module(core)
rng = np.random.default_rng(42)
x = rng.normal(size=(6, 3))
wq, wk, wv = [rng.normal(size=(3, 2)) for _ in range(3)]

def positioned(prefix):
    return prefix + 0.1 * np.arange(len(prefix))[:, None]

def full_last(prefix):
    z = positioned(prefix)
    output, _ = core.scaled_dot_product_attention(
        z @ wq, z @ wk, z @ wv, core.causal_mask(len(z)))
    return output[-1:]

keys = np.empty((0, 2))
values = np.empty((0, 2))
records = []
for step in range(1, len(x) + 1):
    new = x[step-1:step] + 0.1 * (step - 1)
    keys = np.concatenate([keys, new @ wk])
    values = np.concatenate([values, new @ wv])
    cached, _ = core.scaled_dot_product_attention(new @ wq, keys, values)
    reference = full_last(x[:step])
    error = float(np.max(np.abs(cached - reference)))
    records.append({"step": step, "error": error})
    assert np.allclose(cached, reference, rtol=1e-12, atol=1e-12)

changed = x.copy()
changed[0] += 1
stale_error = float(np.max(np.abs(cached - full_last(changed))))
print("逐步输出差异", records)
print("改写历史后沿用旧缓存的差异", stale_error)
assert stale_error > 1e-6
```

六步中，缓存路径只为 6 个新位置各计算一次 K/V；逐步完整重算则处理 $1+2+\cdots+6=21$ 个位置的投影。这是本算例的投影行数，不是运行时间或整模型计算量之比；新 Query 的历史注意力仍在计算。

**检查缓存与完整重算是否一致。** 保持前缀不变，将位置偏移规则同时改在两条路径中，重新核对输出；再只改其中一条，观察差异。最后改写一个历史输入，说明哪些缓存需要重建。真实模型还要逐层核对位置约定、Mask、推理模式和权重版本；例如启用随机 dropout 时，完整重算与缓存不再天然对应同一次确定性计算。

## 执行顺序、上下文长度与数值精度怎样影响复用

<span id="flash-attention"></span>

分块执行改变的是注意力的内存读写组织，不是语言建模目标。机制、数值差异与测量条件见 [8.2](../../08_llm_engineering/02_inference_optimization.md)。

<span id="长上下文"></span>

更长前缀既扩大可用条件，也增加注意力与缓存成本。模型声明支持某个上下文长度，不代表在整个长度范围内都保持相同检索和推理能力。连接模式见[注意力变体](../../04_transformer/extensions/attention_variants.md)，输入与缓存策略比较见 [8.2](../../08_llm_engineering/02_inference_optimization.md)。

<span id="权重量化"></span>

低精度表示会改变数值误差与运行条件，机制公式与质量对照集中在 [8.3](../../08_llm_engineering/01_quantization_distillation.md)。它不改变“预测后继 token”的任务定义，但可能改变模型给出的概率。

<a id="最小性能记录" name="最小性能记录"></a>

## 从输出一致性检查进入资源测量

进入资源比较前，按 [8.1 的基线要求](../../08_llm_engineering/04_evaluation_benchmark.md)固定样本与版本；完整部署记录使用[第 8 章部署实验](../../08_llm_engineering/extensions/inference_deployment.md)。

---

**返回：** [第 5 章：LLM 基础](../README.md)
