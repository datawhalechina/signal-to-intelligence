# 第 8 章：工程配置、测量与部署

给同一批告警日志做分类，只在提示里加四条分类示例，答对的日志数和调用时间会怎么变？把同一张图缩小，传给语言模型的图像向量可能变少，但图里的小字也可能变得难认。比较改动前后的配置，要用同一批任务，看答对多少、等多久、占多少内存。

先把原配置的答对数、耗时和内存用量记下来，作为基线。再换一种推理方式、压缩模型或减少输入，看看节省了什么、原来答对的任务是否开始出错。选定配置后，在目标设备上按实际请求流程再测一次，检查它能否在规定时间和内存限制内完成任务。

![LLM 工程生产反馈闭环](../public/diagrams/ch08-engineering-feedback-loop.svg)

*章节主图：请求经过路由和模型返回结果；质量、延迟、费用与错误记录用于调整配置和版本。*

<a id="最低实践任务" name="最低实践任务"></a>

<a id="回放日志-比较答对数与耗时" name="回放日志-比较答对数与耗时"></a>

**动手入口：** [查看同一批日志在两种提示下的答对数和调用耗时](04_evaluation_benchmark.md#text-cpu-baseline)。

## 小节目录

| 小节 | 要回答的问题 |
|---|---|
| [8.1 基线、指标与测量](04_evaluation_benchmark.md) | 怎样固定任务、记录基线并比较候选配置？ |
| [8.2 推理优化](02_inference_optimization.md) | 缓存、批处理与算子执行怎样改变时延和内存？ |
| [8.3 模型压缩](01_quantization_distillation.md) | 量化、剪枝与蒸馏减少什么开销？ |
| [8.4 成本优化](03_cost_optimization.md) | 怎样按请求量、缓存与设备利用率计算费用？ |
| [8.5 生产系统](05_production_system.md) | 怎样处理限流、权限、超时与版本回滚？ |
| [8.6 多模态输入预算与设备验收](06_edge_multimodal_deployment.md) | 输入压缩后保留了哪些任务信息，目标设备是否满足约束？ |

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第8章-llm工程实践)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 继续研究的问题 | 入口 |
|---|---|
| 真实模型的基线、量化、后端与负载怎样比较 | [部署实验](extensions/inference_deployment.md) |
| 怎样用同一工作负载比较调度、路由与容量 | [服务策略的负载验证](extensions/operations_research_serving.md) |
| 模型怎样导出到设备并检查算子、精度与性能 | [硬件适配](extensions/hardware_acceleration_and_conversion.md) |
