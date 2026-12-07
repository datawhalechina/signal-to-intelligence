# 6.5 应用流程设计：组合提示、资料与工具

**核心问题：** 一条订单请求失败时，怎样分清缺的是输入、政策资料还是工具结果？

顾客问「我的订单符合申请条件吗？」政策文档规定等多久才符合条件，订单工具返回这个订单实际等了多久。两条信息不能互相替代；缺了订单号、没查到政策、工具超时，也应分别记录，而不是都回复「不符合」。

继续看 [6.4 的订单流程记录](04_agent.md#实验-运行规则模拟的工具循环-查看调用记录)。6.4 看工具怎样执行；本节看订单和政策怎样共同支持资格判断，以及证据缺失时应该改哪一步。

<a id="技术路线选择"></a>

<a id="实战案例"></a>
<a id="案例1-企业客服机器人"></a>
<a id="案例2-代码生成助手"></a>
<a id="案例3-数据分析助手"></a>

<a id="迁移练习-让文档依据与工具结果各自保留来源" name="迁移练习-让文档依据与工具结果各自保留来源"></a>

## 只读流程：按订单状态查询政策并保留两类来源

打开 6.4 保存的 `data/generated/ch06/order_workflow.json`。直接来到本节时，从 [6.4 的运行命令](04_agent.md#实验-运行规则模拟的工具循环-查看调用记录)生成一次；已经有文件就继续使用。

在 `cases.normal.trace` 找到 `get_order` 和 `search_policy`。订单显示延迟 6 天，政策要求**超过 5 天**，所以 `answer.eligible = true`；恰好延迟 5 天则不符合。记录里可以分别查到订单来源 `synthetic-order-A` 与查询时刻、政策来源 `synthetic-policy-presale` 与版本 `fixture-v1`。流程只报告判断，不提交申请。

再看 `cases.missing_policy`：订单已经查到，政策却没取到，因此 `answer` 仍为 `null`。这表示缺政策依据，不能把结果写成「不符合申请条件」。

<a id="prompt、微调、rag-和-agent-分别改变什么"></a>
<a id="决策树"></a>
<a id="常用方法对比"></a>
<a id="三种架构模式"></a>
<a id="模式一-简单问答"></a>
<a id="模式二-rag-问答"></a>
<a id="模式三-agent-工作流"></a>

## 根据已有错误决定增加哪个组件

拿上面的 `missing_policy` 复查：已经查到订单，但没拿到预售政策。先修资料查询，再用同一个订单检查政策版本和资格结果。若失败原因是缺订单号，则应请用户补全输入，修检索不会解决这个问题。

| 已观察到的需求或错误 | 可以改哪里 | 怎样验证 |
|---|---|---|
| 缺少订单号，或输出字段不符合要求 | 先校验必填字段；若输入或输出经过模型，再明确提示中的字段与格式；见 [6.1](01_prompt_engineering.md) | 解析或校验能否发现问题，重试是否仍失败 |
| 当前流程没有拿到回答所需的政策 | 先确认政策是否存在，再查查询或检索是否取回正确版本；见 [6.3](03_rag.md) | 返回的政策片段是否包含所需条款，引用是否支持回答 |
| 提示与校验后仍有稳定行为错误，且已有覆盖这些错误的训练样本 | 比较参数更新；见 [6.2](02_finetuning.md) | 独立样本上的目标错误是否减少，原有行为是否退化 |
| 既定规则无法决定下一步，需要模型理解中间结果 | 比较模型选工具与规则基线；见 [6.4](04_agent.md) | 逐步动作、工具返回、停止原因和最终结果是否正确 |

<a id="把模型与部署需求交给工程评估"></a>
<a id="决策检查清单"></a>

## 把流程记录交给模型选型与工程评估

每条请求至少保存以下记录；遇到错误时按执行顺序定位问题：

| 记录 | 用来回答什么 |
|---|---|
| 原始输入、任务约束与期望输出 | 当前请求是否在约定范围内？ |
| 检索片段或工具结果的 ID 与版本 | 回答用了哪个来源，是否错配或过期？ |
| 模型、提示、组件版本及实际执行顺序 | 哪一步发生变化，能否复现？ |
| 原始输出、校验结果与错误类型 | 失败来自表示、资料、生成还是执行？ |
| 请求次数、输入输出长度与失败处理 | 哪些开销需要交给工程实验测量？ |

选模型时先写下日志能否离开本地、允许等多久、哪些答错不可接受，再按 [5.3](../05_llm_basics/03_model_families.md) 筛选候选。带着同一批请求到 [8.1](../08_llm_engineering/04_evaluation_benchmark.md) 记录质量和耗时。

<span id="本节小结"></span>

需要处理图像或音频时，进入[第 7 章的多模态路线](../07_multimodal_llm/README.md#最低实践任务)。

<a id="用同一检索任务固定输入与输出" name="用同一检索任务固定输入与输出"></a>

## 按需练习：用图文检索定位表示错误

<span id="迁移到第-7-章-用图文检索定位表示错误"></span>

### 案例：按描述找图，哪些步骤需要模型或工具

把前面记录输入、来源与错误的方法迁移到图文检索：这里的输出从订单判断换成候选图像及排名。现有项目使用固定英文词表与 18 张合成图像，例如 `a blue triangle on a dark background`（深色背景上的蓝色三角形）：解析描述属性，与图像属性向量比较相似度，再排序。这个封闭任务先用固定工作流完成；新增开放描述或资料问答时，再根据错误记录评估模型需求。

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

<a id="示例-用假设配置比较应用路线与成本"></a>

选读：[`system_design_demo.py`](../../code/ch06_llm_applications/system_design_demo.py)可绘制假设配置图，分数和费用为教学设定，不用于给方法排序。费用计算见 [8.4](../08_llm_engineering/03_cost_optimization.md)。

**下一章：** [第 7 章：多模态 LLM](../07_multimodal_llm/README.md)
