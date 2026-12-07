# 8.2 推理优化

**核心问题：** 如何提高 LLM 服务的吞吐、降低延迟，并控制显存占用？

一次请求感觉慢，可能是第一个 token 迟迟不出现，也可能是开始输出后，每个新 token 都要等很久。[8.1 的日志实测](04_evaluation_benchmark.md#text-cpu-baseline)里，加四条示例后，等到第一个 token 的中位时间从约 0.50 秒增到 0.91 秒，后续生成间隔却接近。这个结果提示先查首段等待；要确认究竟慢在哪个计算步骤，还得分段测量。

首读先在流程图上找到 Prefill 和 Decode，再看[各项耗时怎样记录](#同时记录-ttft、生成间隔、吞吐与峰值显存)。弄清慢的是哪一段，再判断该缩短输入、检查缓存读写，还是调整请求调度。

---

## Prefill 处理输入，Decode 逐步生成 token

自回归生成分成两个阶段：

| 阶段 | 做什么 | 主要瓶颈 |
|------|--------|----------|
| Prefill | 处理输入 prompt，构建初始 KV cache | 常受矩阵计算、输入长度和排队影响 |
| Decode | 每次生成一个新 token | 常受权重/KV 读取、批处理和调度影响 |

长 Prompt 会让 Prefill 变重，长输出会让 Decode 持续占用资源。

与流式信号处理对照时，先看“哪些历史量可以保留”：滤波递推保存状态，因果生成缓存历史 K/V，二者都减少重复计算。K/V 随序列增长占用内存，且依赖模型权重、位置和历史输入；它与固定维度滤波状态的大小和更新规则不同。

![LLM 推理请求的生命周期](../public/diagrams/ch08-inference-request-lifecycle.svg)

*图8.2-1：沿实线追踪入口、分词、调度、Prefill、Decode和返回；反馈路径将生产指标交回路由与配置。*

排查耗时时，先定位等待发生在哪一步：首token变慢时检查排队、输入处理与Prefill；后续生成变慢时检查Decode、KV cache和调度。

---

## 缓存历史 Key/Value，复用已有上下文计算

KV cache 保存历史 token 的 Key/Value，避免每生成一个 token 都重新计算全部上下文。

```text
没有 KV cache：
每一步重新计算完整上下文

有 KV cache：
历史 K/V 复用，只计算新 token
```

代价是显存占用会随上下文长度、batch size 和层数增长。长上下文服务的核心问题之一，就是 KV cache 管理。

标准逐层 K/V 缓存的近似字节数为

$$
M_{\mathrm{KV}}=2BLTH_{kv}d_{head}b,
$$

其中 $B$ 是批大小，$L$ 是层数，$T$ 是缓存长度，$H_{kv}$ 是每层 KV 头数，$d_{head}$ 是头维度，$b$ 是每元素字节数。它不包含页表、分配碎片、量化尺度和临时数组。MQA/GQA 的头共享见[注意力变体](../04_transformer/extensions/attention_variants.md)，这里用实际 KV 头数代入，而非 Query 头数。

---

## 将多个请求组织成批次并调度生成步骤

批处理可以提高 GPU 利用率，但会影响单个请求延迟。

| 策略 | 优点 | 代价 |
|------|------|------|
| 静态 batch | 实现简单 | 请求长度差异大时浪费 |
| 动态 batch | 提高吞吐 | 调度更复杂 |
| 连续批处理 | 适合流式生成 | 需要专门推理框架 |

服务型推理后端通常围绕 batch、KV cache、并行和内存碎片做优化。具体支持范围与收益依赖版本、模型和硬件，应在目标环境中测量。

---

## Flash Attention 用分块减少注意力的显存读写

标准 attention 需要读写完整注意力矩阵，IO 成本高。Flash Attention 通过分块计算减少显存读写，提高训练和推理效率。

它主要解决 IO 和显存访问问题，在相同掩码和注意力定义下计算同一数学算子；由于浮点精度和归约顺序不同，数值结果不要求逐位一致。

分块结合片上中间统计避免显式保存完整分数矩阵，主要降低内存访问与中间存储。标准全注意力的计算量仍近似随长度二次增长；具体速度取决于设备、数据类型、序列形状、Mask 与内核版本。

## 长上下文怎样分别改变输入、连接与缓存

| 改动 | 改变什么 | 同时检查什么 |
|---|---|---|
| 滑动窗口或稀疏连接 | 每个位置的可见范围 | 远距离证据能否传递 |
| 分块摘要或检索片段 | 实际进入模型的内容 | 遗漏、召回和引用支持度 |
| 分页 KV 管理 | 缓存分配与复用 | 碎片、并发与调度开销 |
| 缓存低精度存储 | 每个元素的位宽 | 缓存载荷与任务质量变化 |

这几种改动作用于不同环节，比较时先定位瓶颈，再只改变一个配置。不能把输入缩短后的吞吐与原始长输入直接解释为同一工作负载的内核加速。

---

## 示例：按输入长度、批大小和 KV 头数估算开销

把单请求的输入从 512 增到 1024 个 token，输出预算仍是 128，KV 缓存载荷的估算就从 320 增到 576 MiB。这里算的是缓存张量的大小，不是设备实测的峰值显存。

[`inference_benchmark.py`](../../code/ch08_llm_engineering/inference_benchmark.py) 用模型尺寸公式和预设的每 token 耗时估算结果，输出标记为 `simulated_estimate`。运行：

```bash
python code/ch08_llm_engineering/inference_benchmark.py
```

分别修改 `InferenceConfig` 的 `prompt_tokens`、`batch_size` 或 `kv_heads`，比较估算缓存量与时间。脚本是固定批量算术，未模拟连续批处理的进入、退出或排队；批量收益由预设效率系数给定，不是调度收益实测。

在仓库根目录运行以下对照，固定单请求和 128 个输出 token 的预算，分别改变输入长度与 KV 头数：

```python
from dataclasses import replace
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch08_llm_engineering/inference_benchmark.py")
baseline = demo.InferenceConfig("baseline", batch_size=1, prompt_tokens=512, output_tokens=128)
configs = (baseline, replace(baseline, name="longer_input", prompt_tokens=1024),
           replace(baseline, name="fewer_kv_heads", kv_heads=8))
results = {}
for config in configs:
    result = demo.simulate_inference(config)
    results[config.name] = result
    print(config.name, result.data_kind, "cache MiB:", result.kv_cache_mib,
          "prefill estimate ms:", result.prefill_ms)
```

三个配置的缓存估算分别为 320、576、80 MiB。前两个配置的差别来自缓存长度：输入加上预设的输出预算，总长度从 640 增至 1152。第三个配置把基线的 KV 头数从 32 减至 8，缓存载荷降为四分之一。两种头数沿用相同的时延系数，所以算例中的 Prefill 时间相同；真实 GQA 的计算、质量与后端收益需另行测量。

缓存以 MiB（1024² 字节）报告，接口名称见[代码指南](../appendix/C_code_guide.md#kv-cache-units)。本算例 TTFT 仅取 Prefill 估算，不含排队、分词和网络；`tpot_ms` 为全部模拟 Decode 步的平均耗时，与排除首 token 的服务 TPOT 分开。实际部署时，固定模型、版本、输入输出长度分布和并发条件，在目标设备上测量，并补充任务质量与错误率。

## 同时记录 TTFT、生成间隔、吞吐与峰值显存

同样是等两秒，用户可能在等第一段文字，也可能是第一段很快出现、后面一顿一顿地输出。前者看首 token 延迟，后者看逐 token 间隔。上线测量时可以查这几项：

- 首 token 延迟（TTFT）：排队、分词和 Prefill 后多久开始返回；
- 逐 token 间隔（ITL）：相邻可观察输出 token 的时间差，记录是否被流式缓冲合并；
- 每个输出 token 的平均耗时（TPOT）：注明是否排除首 token。以首 token 到末 token 的时长计算时，输出为 N 个 token 则除以 N−1；N≤1 时该值不适用；
- 端到端延迟：从请求进入到完成，报告 p50/p95/p99；
- 吞吐：请求/秒与 token/秒，并注明输入和输出 token 是否分开；
- 并发、队列长度、峰值显存和 OOM 率；
- 对应配置下的业务质量和错误率。

只优化吞吐可能牺牲交互体验，只优化延迟可能导致 GPU 利用率过低。

---

<span id="本节小结"></span>

---

**下一节：** [8.3 模型压缩](01_quantization_distillation.md)
