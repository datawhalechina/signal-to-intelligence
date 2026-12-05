# 第 6 章：LLM 应用方案

在第 5 章模型基础上，从任务与错误样例选择应用方案：Prompt 调整输入，微调更新参数，RAG 提供外部资料，Agent 动态选择后续行动。它们可以组合，选择依据是任务瓶颈。

![LLM 应用方案选型图](../public/diagrams/ch06-solution-selection.svg)

*章节主图：从输入表达、稳定行为、外部资料和动态行动四类需求分支选择方法，再用同一任务检查效果与代价。*

## 小节目录

先用 6.1 明确任务与输出，再按需要阅读 6.2—6.4，最后在 6.5 组合流程。规则可以编排查询、条件分支与参数传递；需要模型在运行时选择工具、步骤或停止时，再考虑 Agent。

| 小节 | 要回答的问题 |
|---|---|
| [6.1 Prompt 工程](01_prompt_engineering.md) | 怎样写清任务、示例与输出约束？ |
| [6.2 任务微调](02_finetuning.md) | 哪些错误需要训练数据与参数更新？ |
| [6.3 RAG](03_rag.md) | 怎样检索外部资料并核对回答依据？ |
| [6.4 Agent](04_agent.md) | 怎样根据工具返回选择下一步，并控制停止条件？ |
| [6.5 应用流程设计](05_system_design.md) | 怎样组合资料、模型与工具，得到最小可验证流程？ |

本章交付应用流程与错误分析。图像、音频的表示和对齐进入[第 7 章](../07_multimodal_llm/README.md)；硬件、并发、量化、费用测量与上线恢复进入[第 8 章](../08_llm_engineering/README.md)。文本应用可直接从本章进入第 8 章。

## 最低实践任务

先列出任务的输入、期望输出与已知错误，再从下面两条路线任选一条。按错误选择 Prompt、微调、RAG 或 Agent 中可能有用的组件，说明要改变什么；四种方法不要求逐一实现。

```bash
# 路线 A：比较提示，复算保存的真实日志分类结果
python -m projects.prompt_comparison.main
# 或路线 B：检查只读工具流程的正常与失败状态
python -m projects.prompt_comparison.tool_workflow
```

第一条命令复算真实 BGL 日志分类记录，比较零样本与四条示例；第二条运行合成订单与政策的只读流程，并记录失败状态。默认不下载模型、不调用 API。[项目说明](../../projects/prompt_comparison/README.md)区分真实模型生成、离线复算与规则工作流。

路线 A：记录两种提示的测试正确数，并选两条样本对照输入、标签与预测；有改善或退化时分别标出，没有改善也如实记录。路线 B：比较正常返回与缺输入、缺资料或超时中的一种，记录调用轨迹、终止状态和返回依据。

完成标准：提交所选路线的结果对照与一个错误解释，再写出下一步要修改的组件及验证方法。原有 RAG 脚本用于观察词法检索与提示组装，作为选读实验，不运行生成模型。

## 代码实验

| 入口 | 实际执行什么 |
|---|---|
| [提示对照项目](../../projects/prompt_comparison/README.md) | 复算真实日志分类结果与运行只读工具流程；模型重跑可选 |
| [`prompt_demo.py`](../../code/ch06_llm_applications/prompt_demo.py) | 选读：假设策略分数与投入示意，不作方法排名 |
| [`finetuning_demo.py`](../../code/ch06_llm_applications/finetuning_demo.py) | 全量更新与 LoRA 的参数量计算 |
| [`rag_demo.py`](../../code/ch06_llm_applications/rag_demo.py) | 词法向量检索与提示组装 |
| [`agent_demo.py`](../../code/ch06_llm_applications/agent_demo.py) | 离线工具循环与错误累积示例 |
| [`system_design_demo.py`](../../code/ch06_llm_applications/system_design_demo.py) | 选读：用假设配置绘图，不作技术路线排名 |

模型服务与可选依赖见[代码运行指南](../appendix/C_code_guide.md)。默认示例的执行范围以各节说明为准。

## 专题阅读

| 遇到的问题 | 入口 |
|---|---|
| 微调数据怎样转换，如何核对更新、保存与重载 | [数据转换与训练检查](extensions/finetuning_advanced.md) |
| 召回、分块、排序和引用怎样改进 | [RAG 误差分析](extensions/rag_advanced.md) |
| 参数、权限、重试与任务状态怎样检查 | [工具调用的校验、权限与故障处理](extensions/agent_advanced.md) |
| 有可靠验证器时是否值得增加候选与搜索 | [提示搜索与额外调用](extensions/prompt_search.md) |
| 所选应用怎样做部署对照实验 | [第 8 章部署实验](../08_llm_engineering/extensions/inference_deployment.md) |
