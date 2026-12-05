# 第 8 章：工程配置、测量与部署

承接第 6 章的应用流程与第 7 章的多模态表示，比较模型和输入配置怎样影响质量、内存、延迟与费用。最低目标是完成可解释的配置对照，接入真实模型与设备后再做部署验证。

![LLM 工程生产反馈闭环](../public/diagrams/ch08-engineering-feedback-loop.svg)

*章节主图：请求经过路由和模型返回结果；质量、延迟、费用与错误记录用于调整配置和版本。*

## 小节目录

先在 8.1 固定任务与测量方法，记录基线；再用 8.2 定位推理开销，按 8.3 比较压缩配置，在 8.4 计算费用。8.5 讨论运行控制与恢复，8.6 将多模态输入预算接入同一评价。

| 小节 | 要回答的问题 |
|---|---|
| [8.1 基线、指标与测量](04_evaluation_benchmark.md) | 怎样固定任务、记录基线并比较候选配置？ |
| [8.2 推理优化](02_inference_optimization.md) | 缓存、批处理与算子执行怎样改变时延和内存？ |
| [8.3 模型压缩](01_quantization_distillation.md) | 量化、剪枝与蒸馏减少什么开销？ |
| [8.4 成本优化](03_cost_optimization.md) | 怎样按请求量、缓存与设备利用率计算费用？ |
| [8.5 生产系统](05_production_system.md) | 怎样处理限流、权限、超时与版本回滚？ |
| [8.6 多模态输入预算与设备验收](06_edge_multimodal_deployment.md) | 输入压缩后保留了哪些任务信息，目标设备是否满足约束？ |

文本路线从第 5—6 章进入通用工程部分，无需先完成第 7 章；音频路线先完成 7.2，再读 8.6。真实模型部署实践还需相应模型权重、运行时与设备。

多模态路线完成 8.1—8.3 后可直接进入 8.6，按图像、音频或生成任务任选一条实践；需要对外提供服务时再结合 8.4—8.5 核算费用并设置运行控制。

已有模型实测可选读 [8.1 的工作站实例](04_evaluation_benchmark.md#workstation-cpu-baseline)：沿用第 7 章的描述生成，固定输出条件后测预热延迟与进程 RSS。它是当前工作站 CPU 基线，不代表 GPU、端侧或功耗结果。

文本路线可用 [8.1 的日志任务测量](04_evaluation_benchmark.md#text-cpu-baseline)：复用第 6 章的提示与测试样本，分别保存质量、实际 token、首 token、总耗时和 RSS；另用固定形状前向探针检查输入长度与缓存步数。

图像路线可读 [8.6 的 CLIP 输入预算](06_edge_multimodal_deployment.md#clip-input-budget-resources)：实际编码位置与输入细节分开对照，并检查为什么前向加快不代表进程RSS同比下降。它是当前工作站的编码器测量，不是生成或端侧成绩。

本章有三种执行层次：公式估算检查预算算术，工作站实测比较实际质量和资源，目标设备验收检查端侧约束；后两者不能用前一层的结果代替。

## 最低实践任务

任选一条路线：实际运行时固定其他条件、改变一个配置；回放保存记录时，选择同一任务的两档配置复算对照。

| 路线 | 修改什么 | 保存什么结果 |
|---|---|---|
| 云端费用或推理估算 | 缓存命中率、输入长度或批大小，三选一 | 修改前后的月 token 费用，或 KV cache、时延与吞吐估算 |
| 已完成 7.2 的音频实验 | 按 [8.6 最低实践](06_edge_multimodal_deployment.md#最低实践任务)改变时间分箱数 | 检索指标、特征数组字节数与本机计时 |
| 已完成 7.1 的图文投影训练 | 按 [8.3](01_quantization_distillation.md)比较 float64 与 INT8 权重载荷 | 验证选型、测试检索指标、载荷字节数及本机计时 |
| 已保存的图像／生成记录 | 按 [8.6 最低实践](06_edge_multimodal_deployment.md#最低实践任务)读取 CLIP 或 Qwen 的两档配置 | 输入数量、任务质量来源、耗时与内存，以及一项仍缺少的质量证据 |

保存一张基线与候选配置的对照表，注明版本、参数、单位与结果来源，解释收益与代价。质量下限来自任务要求，质量结果应由实际评估提供，尚未评估的配置标记为待测。再写出一个告警阈值与触发后的处理方式；回放任务中的自拟阈值标为练习值。

云端脚本使用教学价格或预设时延计算估算值；音频实验测量检索结果、数组存储和本机运行时间。设备峰值内存与功耗需在目标设备上另行测量。

## 代码实验

| 入口 | 实际执行什么 |
|---|---|
| [`quantization_demo.py`](../../code/ch08_llm_engineering/quantization_demo.py) | 合成权重的量化误差与压缩示例 |
| [`inference_benchmark.py`](../../code/ch08_llm_engineering/inference_benchmark.py) | 缓存公式与预设时延估算 |
| [`cost_calculator.py`](../../code/ch08_llm_engineering/cost_calculator.py) | 教学价格卡上的 token 费用 |
| [`compression.py`](../../projects/audio_event_detection/compression.py) | 音频时间分箱后的质量、数组存储与本机算法计时 |

通用示例运行 `make run-exp-ch08`；音频实验运行 `make run-project-audio-compression`。输出范围与依赖见[代码运行指南](../appendix/C_code_guide.md)和 [8.6 音频实践](06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么)。

## 专题阅读

| 继续研究的问题 | 入口 |
|---|---|
| 真实模型的基线、量化、后端与负载怎样比较 | [部署实验](extensions/inference_deployment.md) |
| 怎样用同一工作负载比较调度、路由与容量 | [服务策略的负载验证](extensions/operations_research_serving.md) |
| 模型怎样导出到设备并检查算子、精度与性能 | [硬件适配](extensions/hardware_acceleration_and_conversion.md) |
