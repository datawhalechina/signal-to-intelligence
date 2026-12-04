# 公开日志上的提示对照与只读工具流程

本项目服务第 6 章：先比较真实模型在固定分类任务上的输出，再检查工具执行的失败路径。两项实验分别记录；分类结果来自真实模型，订单流程使用明确的合成资料，不连接业务服务。

## 默认离线复算，不下载模型或调用 API

从仓库根目录运行：

```bash
python -m projects.prompt_comparison.main
python -m projects.prompt_comparison.tool_workflow
python -m projects.prompt_comparison.plot
```

第一条命令读取 `reference_results.json`，核对来源组隔离、提示、样本数量并复算指标；第二条输出正常、缺输入、资料缺失、超时及预算耗尽记录；第三条仅从保存结果绘图。离线复算不代表重新运行模型。

## BGL 数据来源与固定划分

使用 [Loghub BGL](https://github.com/logpai/loghub/blob/dd61d0952749ee7963bde24220d1be5ede023033/BGL/README.md) 的 2,000 行结构化样本。原始 `Label` 为 `-` 表示非告警，其余为告警；任务标签为 `normal`／`alert`。本任务不提取不存在真值的故障字段，也不把告警标签解释为未来故障预测。

- 仓库修订：`dd61d0952749ee7963bde24220d1be5ede023033`。
- CSV SHA-256：`3fe74103c0b02a28514534e2a47257a3f770135ca61afd425bbd3b9d6a31fe26`。
- 按 `EventTemplate` 分组，用模板 SHA-256 排序，每组取最小 LineId 的一条记录。
- 每类取 2 个示例组、2 个开发组、8 个测试组：共 4／4／16 条，来源 ID、模板组和文本不交叉。
- 模型只读取 `Content`，不接收原始 Label、Level、EventId 或 EventTemplate。模板仅用于划分。
- 测试集按类平衡，是小规模机制实验，不估计生产告警比例；模板隔离不等于跨系统泛化，预训练重叠未审计。

数据仅按上游研究／学术条件使用，保留项目来源与引用；许可全文见 [DATA_LICENSE.txt](DATA_LICENSE.txt)。引用：Oliner 与 Stearley，*What Supercomputers Say: A Study of Five System Logs*，DSN 2007；Zhu 等，*Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*，ISSRE 2023。模型许可另见其模型仓库。

## 真实模型运行条件与结果

2026-12-03 使用已缓存的 `Qwen/Qwen2.5-0.5B-Instruct`，固定修订 `7ae557604adf67be50417f59c2c2f167def9a775`；CPU float32、2 个线程、贪心生成、最多 32 个新 token。实际软件版本与权重、配置、tokenizer 哈希记录在报告中。未训练参数，也未根据测试输出调整提示。

| 测试方案 | 分类正确 | JSON 格式通过 | 执行失败 |
|---|---:|---:|---:|
| 零样本提示 | 13/16 | 16/16 | 0 |
| 同一提示＋四条示例 | 11/16 | 16/16 | 0 |

两组开发集均为 3/4。测试中少样本方案改善 1 条、退化 3 条、共同错误 2 条、共同正确 10 条。格式正确与分类正确分开评分；非法 JSON、重复键、额外字段、未知标签和调用失败都留在分母中。本地接口未实现 JSON schema 强约束，第三组明确记为 `not_run`，不是零分或已完成。

例如 LineId 299 从错误变为正确，而 622、1394、1208 从正确变为错误；两组都把 1989、1203 误判为告警。原始文本、完整消息序列和原始回答保存在报告中，可以逐条核对。该结果支持检查示例覆盖与模型判断，不支持“少样本一定更好”或“小模型不适合日志任务”。

报告中的耗时为此次调用记录，未做预热与负载基准，不用于部署性能结论。

## 可选：重新下载公开样本并运行缓存模型

原始 CSV 与模型不随项目提交。先阅读许可，再显式下载：

```bash
mkdir -p projects/prompt_comparison/outputs
curl -fL https://raw.githubusercontent.com/logpai/loghub/dd61d0952749ee7963bde24220d1be5ede023033/BGL/BGL_2k.log_structured.csv -o projects/prompt_comparison/outputs/BGL_2k.log_structured.csv
```

准备兼容 Qwen2.5 的 PyTorch／Transformers 环境，将固定模型修订的快照路径替换到命令中：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m projects.prompt_comparison.main \
  --run-model --model-path /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --output projects/prompt_comparison/outputs/my_run.json
python -m projects.prompt_comparison.main --report projects/prompt_comparison/outputs/my_run.json
```

默认读取 `reference_results.json`；重跑输出到忽略目录 `outputs/`，不覆盖参考结果。参数、示例与数据选择规则先冻结，再执行模型。后续若依据这些测试错误修改提示，应另设测试数据。

## 工作站测量：任务调用与固定形状探针

默认复算已有记录：

```bash
python -m projects.prompt_comparison.workstation
```

`workstation_results.json` 沿用原模型与测试数据：每个提示模式先预热两次，再按固定顺序运行 16 条测试查询、重复三轮，共 96 次串行调用。独立任务仍只有 16 个，三轮不当作 48 个独立样本。

| 条件 | 输入 token 范围 | 原始输出 token | 调用中位耗时 | 首 token 中位耗时 | 平均 token 间隔的中位数 |
|---|---:|---:|---:|---:|---:|
| 零样本 | 82—192 | 7 | 0.977 秒 | 0.497 秒 | 0.079 秒 |
| 四条示例 | 195—305 | 7 | 1.408 秒 | 0.913 秒 | 0.080 秒 |

计时从 `generate` 开始，排除消息格式化、分词、加载和预热；无排队、网络或并发。首 token 由 streamer 收到首个新 token 时记录，输出计数包含生成的 EOS 等特殊 token。TPOT 按首至末 token 时间差除以 N−1，N≤1 时不计算。原始文本与第 6 章记录全部一致，独立测试正确数仍为 13/16 与 11/16，格式均通过；这不是对提示进行新一轮选型。

报告另用人工重复 token 输入，分别固定 64／256 个输入位置、4／16 个输出位置，测量一次 Prefill 与后续缓存前向。这里没有语言任务、采样或质量分数，也不把前向耗时称为服务 TTFT。它用于区分输入形状与缓存步数，结果与任务调用分开报告。

内存通过 Linux `/proc/self/status` 记录，任务结束时当前 RSS 约 2.64 GiB、生命周期高水位约 3.51 GiB；包括库、权重、加载与预热，不是显存或单次请求隔离峰值。后续人工前向探针的内存记录另列。记录来自一轮固定顺序的 CPU 测量，不外推生产尾延迟或并发容量。

显式重跑：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m projects.prompt_comparison.workstation \
  --run-model --model-path /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --output projects/prompt_comparison/outputs/workstation_new.json
```

## 小规模 LoRA 更新与独立重载

```bash
python -m projects.prompt_comparison.lora_training
```

默认核对 `lora_results.json` 中原始输出并复算指标，不加载模型。真实运行使用同一来源隔离的 4 个示例训练、4 个开发样本选步、16 个测试样本最终评价。固定 rank=4、alpha=4、学习率 0.001，更新 q_proj/v_proj 的 270,336 个适配器参数；12 次更新中按开发损失比较第 0／4／8／12 步，选择第 8 步。

实现直接使用 PyTorch 的低秩线性层，属于教学 LoRA，不是 PEFT 检查点格式。标签只覆盖回答及 EOS，提示位置为 -100；梯度按有效回答 token 加权。B 初始为零，插入适配器后的初始 logits 与原模型完全相同。首次 A 梯度范数和为 0，B 为约 14.93；随后参数确实更新，冻结权重的哈希保持不变。

| 检查 | 实际结果 |
|---|---|
| 训练与更新 | 已执行，只有适配器可训练；完整配置与损失历史在报告中 |
| 保存与独立重载 | 新建同一基础模型并加载适配器，测试 token 与保存前一致 |
| 独立测试分类 | 未微调 13/16，选定检查点 12/16，重载后 12/16 |
| 格式 | 三组均为 16/16 |

机制验证通过，但任务收益未通过。训练与开发损失下降不代表测试改善；此实验不建议替换原模型，也不把此前 Few-shot 退化当成必须微调的证据。样本很小，验证选择与评测记录也不支持跨系统结论。

需要模型及 PyTorch／Transformers 的真实重跑：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m projects.prompt_comparison.lora_training \
  --run-training --model-path /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 \
  --output-dir projects/prompt_comparison/outputs/lora_new
```

`adapter.pt` 只包含适配器张量，加载时使用 `weights_only=True`，并先核对基础模型修订、模块名、rank 与 alpha。基础权重、适配器与临时输出不提交；报告保存权重与适配器哈希。只加载可信来源的文件。

## 只读工具循环与组合流程

`tool_workflow.py` 只允许 `get_order(order_id)` 和 `search_policy(category)` 两个合成只读工具。执行器校验工具与参数，限制轮数、调用数和单次等待，记录重复调用与停止原因。模型决策未接入：这里检验的是执行器，不是 Agent 的模型能力。

订单流程固定为“读取订单 → 查询对应政策 → 比较延迟条件 → 返回两种来源”。政策保留版本，订单保留查询时刻；缺订单 ID 返回 `needs_input`，资料缺失返回 `tool_failure`，超时返回 `tool_timeout`，预算耗尽和无进展分别返回独立状态。只有完成流程才返回结论；没有发送申请或其他写操作。

单次等待超时不意味着底层任务取消；线程只用于演示只读查询期限，不适用于不可撤销写操作或不受信任代码。进一步的授权、写操作幂等与恢复设计见第 6 章工具专题，真实设备与服务测量归第 8 章。
