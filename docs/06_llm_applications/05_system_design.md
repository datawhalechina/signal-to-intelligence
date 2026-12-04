# 6.5 应用流程设计：组合提示、资料与工具

**核心问题：** 怎样把请求、候选、模型和工具组织成可检查的流程，并判断下一步应改哪一部分？

本节交付请求样例、流程草图和错误记录。方法机制回查 [6.1 提示](01_prompt_engineering.md)、[6.2 任务微调](02_finetuning.md)、[6.3 检索增强](03_rag.md)与 [6.4 动态工具选择](04_agent.md)；并发、设备与运行恢复进入第 8 章。

<a id="技术路线选择"></a>

## 用同一检索任务固定输入与输出

### 案例：按描述找图，哪些步骤需要模型或工具

目标是按描述返回候选图像及排名。现有项目使用固定英文词表与 18 张合成图像，例如 `a blue triangle on a dark background`（深色背景上的蓝色三角形）：解析描述属性，与图像属性向量比较相似度，再排序。这个封闭任务先用固定工作流完成；新增开放描述或资料问答时，再根据错误记录评估模型需求。

<div class="concept-diagram" tabindex="0" role="region" aria-label="固定检索与评价流程图，可横向滚动">

![固定检索流程怎样把候选排名交给独立评价](../public/diagrams/ch06-workflow-evidence-handoff.svg)

</div>

*图 6.5-1：上排是可运行的规则检索，下排用已知配对检查排序；图中属性使用中文释义。正确配对参与离线评价，不作为每条查询的正确答案输入编码器。先看错误候选差哪个属性，再决定修改表示、训练映射或比较压缩配置。*

窄屏可横向滚动，或[打开 SVG 原图](../public/diagrams/ch06-workflow-evidence-handoff.svg)查看。

```bash
python -m projects.image_text_retrieval.main
```

默认入口评价固定数据集，不提供任意文本的交互查询。用同一条描述查看两组表示的候选与正例排名：

```python
import numpy as np
from projects.image_text_retrieval.main import run_experiment

result = run_experiment()
query = "a blue triangle on a dark background"
column = next(i for i, caption in enumerate(result["captions"]) if caption.text == query)
for baseline in ("coarse_without_shape", "full_attributes"):
    scores = result["similarities"][baseline][:, column]
    order = np.argsort(-scores, kind="stable")
    ranked_ids = [result["images"][i].image_id for i in order]
    print(baseline, ranked_ids[:3], "correct rank:", ranked_ids.index("blue-triangle-dark") + 1)
```

省略形状时，前三个候选都符合颜色和背景，正例排第 3；完整属性下正例排第 1。固定查询与候选库后，错误可定位到形状信息遗漏。保存候选 ID、分数、正例排名与错误属性；字段说明见[项目说明](../../projects/image_text_retrieval/README.md)。

| 阶段 | 在同一任务上改变什么 | 保存什么证据 |
|---|---|---|
| 本节 | 固定请求、候选库与处理顺序 | 输入、输出、候选来源和错误记录 |
| [7.1](../07_multimodal_llm/01_vision_language.md) | 用独立划分训练小投影器 | 初始与选定权重、正例排名 |
| [8.3](../08_llm_engineering/01_quantization_distillation.md) | 比较选定权重的数值精度 | 任务指标、权重载荷与回退条件 |

<a id="prompt、微调、rag-和-agent-分别改变什么"></a>
<a id="决策树"></a>
<a id="常用方法对比"></a>
<a id="三种架构模式"></a>
<a id="模式一-简单问答"></a>
<a id="模式二-rag-问答"></a>
<a id="模式三-agent-工作流"></a>

## 根据已有错误决定增加哪个组件

先用相同请求比较改动前后结果，再决定是否保留新增组件：

| 已观察到的需求或错误 | 候选改动与机制入口 | 检查改动是否有效 |
|---|---|---|
| 输入含未约定的属性，或输出字段不符合要求 | 明确输入范围、示例和格式校验；见 [6.1](01_prompt_engineering.md) | 解析或校验能否发现问题，重试是否仍失败 |
| 回答需要当前流程没有的资料 | 检索并传递相应版本的来源；见 [6.3](03_rag.md) | 候选是否含答案，引用是否支持回答 |
| 提示与校验后仍有稳定行为错误，且已有覆盖这些错误的训练样本 | 比较参数更新；见 [6.2](02_finetuning.md) | 独立样本上的目标错误是否减少，原有行为是否退化 |
| 下一步操作需要随中间结果变化 | 比较动态工具选择；见 [6.4](04_agent.md) | 逐步动作、工具返回、停止原因和最终结果是否正确 |

这些需求可以同时出现。例如，检索资料解决来源缺失，输出校验检查结构；分别记录召回与校验结果，就能定位资料缺失或格式错误。按任务需要选择组件即可。

<a id="实战案例"></a>
<a id="案例1-企业客服机器人"></a>
<a id="案例2-代码生成助手"></a>
<a id="案例3-数据分析助手"></a>

## 只读流程：按订单状态查询政策并保留两类来源 {#迁移练习-让文档依据与工具结果各自保留来源}

先运行合成订单与政策的只读流程：

```bash
python -m projects.prompt_comparison.tool_workflow
```

正常案例读取订单 A，按其类别查询政策，比较延迟天数与条件，返回订单来源、政策版本、查询时刻和判断；没有生成式回答或提交申请。缺订单号返回 `needs_input`，资料缺失返回 `tool_failure`，超时返回 `tool_timeout`，预算耗尽不会写成成功。完整实现与记录见[项目说明](../../projects/prompt_comparison/README.md)。

将该流程迁移到自己的资料时，先画出数据来源：政策文档保留版本、片段和引用，订单结果保留订单 ID、查询时刻与状态。若查询路径固定，可使用确定性 API 工作流；只有下一步随返回结果改变时，再检查是否需要动态决策。

给草图加入“文档缺失”“订单ID缺失”“工具超时”三种输入，分别写出请求补充、停止或转交处理的条件。这个合成流程练习的是组件交接；政策依据来自文档，订单状态来自订单查询，各自保留来源。迁移到代码或数据分析任务时，同样保存生成候选、校验结果和工具返回值。

<a id="把模型与部署需求交给工程评估"></a>
<a id="决策检查清单"></a>

## 把流程记录交给模型选型与工程评估

每条请求至少保存以下记录；遇到错误时按执行顺序定位问题：

| 记录 | 用来回答什么 |
|---|---|
| 原始输入、任务约束与期望输出 | 当前请求是否在约定范围内？ |
| 候选、文档或工具结果的 ID 与版本 | 回答用了哪个来源，是否错配或过期？ |
| 模型、提示、组件版本及实际执行顺序 | 哪一步发生变化，能否复现？ |
| 原始输出、校验结果与错误类型 | 失败来自表示、资料、生成还是执行？ |
| 请求次数、输入输出长度与失败处理 | 哪些开销需要交给工程实验测量？ |

模型候选按 [5.3](../05_llm_basics/03_model_families.md)核对架构、训练阶段和交付方式。另写明数据能否离开本地、允许延迟、质量下限与预算，再进入 [8.1 的基线评价](../08_llm_engineering/04_evaluation_benchmark.md)和[部署实验](../08_llm_engineering/extensions/inference_deployment.md)。任务复杂度与模型规模只能帮助建立候选集，实际选择依据是固定任务上的质量与资源测量。

## 本节小结

- 先把请求、候选与结果连成可回查的记录，再比较方案。
- 每次改动对应一个已观察到的错误，其他条件保持一致。
- 交付流程与错误样例后，再测量模型、硬件、延迟与费用。

<a id="示例-用假设配置比较应用路线与成本"></a>

选读：[`system_design_demo.py`](../../code/ch06_llm_applications/system_design_demo.py)可绘制假设配置图，分数和费用为教学设定，不用于给方法排序。费用计算见 [8.4](../08_llm_engineering/03_cost_optimization.md)。

**继续工程测量：** [第 8 章部署实验](../08_llm_engineering/extensions/inference_deployment.md)

**下一章：** [第 7 章：多模态 LLM](../07_multimodal_llm/README.md)
