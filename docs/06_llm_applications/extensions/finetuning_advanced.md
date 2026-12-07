# 选读：微调数据转换、训练检查与适配器保存

<span id="扩展-微调工程实践"></span>
<span id="概览"></span>

**所属章节：** [第 6 章：LLM 应用](../README.md) | **前置阅读：** [6.2 任务微调](../02_finetuning.md)。

把一条日志误判改写成训练样本后，先检查问题和正确答案能否转换为训练程序接收的消息。训练后再检查哪些参数实际更新，保存后能否加载回同一配置。下面的数据转换可以单独试；要验证实际更新和重载，按[日志 LoRA 实验](../../../projects/prompt_comparison/README.md#小规模-lora-更新与独立重载)准备数据、权重与环境。任务结果则用独立日志对照。

如果还没决定更新哪些参数，可先看[第 5 章参数高效微调方法对照](../../05_llm_basics/extensions/finetuning_survey.md)。

<a id="数据准备" name="数据准备"></a>

## 将原始记录转换为明确的消息序列

<span id="数据格式"></span>

Alpaca 常用 instruction/input/output 表示单轮任务，ShareGPT 常用 conversations 保存多轮消息。它们是中间约定，不是所有训练框架通用的模型输入；保留原始记录与来源 ID，再按实际加载器转换。

以下函数只处理两种约定中的**完整、交替的纯文本用户—助手对话**。系统消息、工具调用、多模态字段等需要另外定义转换规则，不能静默丢弃。这里的人工文本只用于检查格式，不是公开训练集或效果验证：

```python
def training_messages(record, format_name):
    def nonblank(value, field):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must contain text")
        return value

    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    if format_name == "alpaca":
        if set(record) - {"instruction", "input", "output"}:
            raise ValueError("unsupported Alpaca field")
        instruction = nonblank(record.get("instruction"), "instruction")
        context = record.get("input", "")
        if not isinstance(context, str):
            raise ValueError("input must be text")
        user = instruction + ("\n" + context if context.strip() else "")
        return [
            {"role": "user", "content": user},
            {"role": "assistant", "content": nonblank(record.get("output"), "output")},
        ]
    if format_name == "sharegpt":
        if set(record) != {"conversations"}:
            raise ValueError("unsupported ShareGPT fields")
        turns = record["conversations"]
        if not isinstance(turns, list) or not turns or len(turns) % 2:
            raise ValueError("provide complete user-assistant pairs")
        result = []
        for index, turn in enumerate(turns):
            expected = "human" if index % 2 == 0 else "gpt"
            if (not isinstance(turn, dict) or set(turn) != {"from", "value"}
                    or turn.get("from") != expected):
                raise ValueError("unexpected role or message fields")
            result.append({
                "role": "user" if expected == "human" else "assistant",
                "content": nonblank(turn["value"], "message"),
            })
        return result
    raise ValueError("unsupported format")


example = {"instruction": "提取告警类型", "input": "设备温度超过上限", "output": "温度告警"}
assert training_messages(example, "alpaca")[-1]["content"] == "温度告警"
dialogue = {"conversations": [
    {"from": "human", "value": "设备温度超过上限"},
    {"from": "gpt", "value": "温度告警"},
]}
assert training_messages(dialogue, "sharegpt")[0]["role"] == "user"
```

这个函数不检查告警分类是否正确，也不检查数据许可或泄漏。样本 ID、来源组和划分信息由外层记录保留，不能因转换消息而丢掉。

<a id="数据质量检查" name="数据质量检查"></a>

### 先划分来源，再处理重复与改写

真实训练优先选用许可和来源明确的公开数据，记录版本、文件哈希与适用任务。按文档、设备、用户或其他来源组划分训练/验证/测试，再检查同源片段、近重复与标签分歧。

<span id="数据增强"></span>

指令改写、回译和合成回答须经过核验；同一原样本的变体留在同一来源组。混合任务时保存采样配比与各组覆盖，不把生成更多近似句子当作新增任务覆盖。

数据规模通过学习曲线决定。改变样本量时记录训练 token、更新预算与新增覆盖，并用固定验证规则观察收益；不套用通用最低条数。

<span id="数据规模实验"></span>

## 用目标模板核对 token、回答位置与截断

消息序列还不是模型训练输入。固定模型与 tokenizer 修订后，使用该模型要求的 chat template；没有模板的模型需显式设计格式，而不是从别的模型复制角色标记。

以 Transformers 为例，完整训练对话通常设置 `add_generation_prompt=False`。若先用 `tokenize=False` 得到文本，后续分词还要避免重复添加特殊 token；具体约定见[官方模板说明](https://huggingface.co/docs/transformers/v4.53.2/en/chat_templating)。按自己锁定的依赖版本核对接口。

训练前抽查解码后的完整样本和监督标签：

- 角色、边界与结束 token 是否符合目标模型；指令与回答是否保持正确对应。
- 若只训练助手回答，用户、系统与 padding 位置是否按损失约定忽略；若采用全序列目标，明确写出差别。
- 因果标签移位由模型还是数据层完成，避免重复移位。
- 截断后是否仍有受监督回答 token；不能只检查序列长度而忽略答案被截掉。

<a id="主流微调工具" name="主流微调工具"></a>

## 按训练流程选择工具，而不是套用品牌清单

<span id="peft-hugging-face"></span>
<span id="llama-factory"></span>
<span id="unsloth"></span>
<span id="工具选型建议"></span>

先检查目标版本是否支持模型、数据模板、所需可训练模块、量化格式和保存方式，再用同一小批数据跑通一次更新。使用封装工具也应能导出实际配置、模块名、标签掩码和检查点；需要自定义损失或采样时，检查接口能否保留这些行为。

选型后锁定依赖，保留可复现环境与所用官方说明。

<a id="训练配置参考" name="训练配置参考"></a>

## 核对实际可训练参数和一次更新

<span id="关键超参数"></span>

LoRA rank、缩放和目标模块的含义见第 5 章。这里检查目标模型中是否真的存在这些模块，哪些权重被冻结，是否额外训练嵌入或输出层。打印并保存实际名称、形状与参数量，不复制其他架构的固定占比。

一次试运行按下面顺序检查：

```text
转换后的消息 → 目标模板与标签 → 前向损失
→ 反向梯度 → 参数更新 → 独立验证 → 保存并重载
```

损失应与监督位置一致；核对预期参数是否接到梯度路径，并比较更新前后的参数。某个初始化或某一步的零梯度不自动代表故障，需结合参数化与连续更新检查。资源预算、梯度累积、调度和恢复状态统一见[第 5 章训练过程](../../05_llm_basics/extensions/llm_training_details.md)。

每次运行记录模型/tokenizer 修订、模板与数据哈希、来源划分、可训练模块、方法配置、学习率、有效 token、更新数、精度和选定检查点。起点配置不是跨模型推荐值，实际值由开发阶段的训练与验证决定。

<a id="训练监控" name="训练监控"></a>

### 用观测结果定位数据、梯度与数值问题

梯度范数没有跨模型通用正常区间，损失曲线也不要求逐步单调下降：

| 现象 | 先检查什么 |
|---|---|
| 损失不下降 | 回答标签、loss mask、目标模块梯度、参数是否更新，再检查学习率 |
| NaN / Inf | 首个异常张量、空监督样本、数值范围与损失缩放 |
| 训练改善而验证回退 | 来源重叠、分布差异、选择规则和拟合程度 |
| 输出角色或格式混乱 | 模板、特殊 token、训练回答与推理提示是否一致 |

这些现象不是单一故障的证明，先保留异常样本与配置再改参数。

<a id="评估与合并" name="评估与合并"></a>

## 保存适配器、基础模型身份与独立评价

<span id="评估微调效果"></span>

使用同一固定测试集，对比未微调模型与选定检查点，保存实际输入、原始输出、解码配置和逐条评分。先按目标模型接口准备 token 输入，再调用生成接口。质量与裁判方法见[评估设计](../../05_llm_basics/extensions/evaluation_survey.md)，训练损失用于观察拟合过程，任务收益由独立评价确定。

适配器文件通常不包含完整基础权重，重载需要正确的基础模型及对应配置；格式见[PEFT 检查点说明](https://huggingface.co/docs/peft/main/developer_guides/checkpoint)。另存 tokenizer、模板版本与数据/配置记录；需要恢复训练时还要保存优化器等状态，不能只保存适配器。

<a id="合并-lora-权重" name="合并-lora-权重"></a>

### 先验证重载，再决定是否合并

合并是可选部署步骤，不是训练完成的必经步骤。使用训练时同一基础模型修订，不任意把 base、instruct 或其他版本替换为“同系列模型”。合并支持与误差取决于方法、精度和工具配置；采用合并时，对照合并前后输出与任务指标，部署测量继续交给第 8 章。

<a id="后续步骤" name="后续步骤"></a>

## 用失败样本形成下一轮数据和发布检查

<span id="常见坑与避坑指南"></span>

先保存未微调基线、开发阶段选型结果、最终测试结果和重载检查，再考虑发布。新失败案例进入开发或回归集；若据此继续改方案，后续评价另保留未参与修改的数据。

**用三个不完整样本测试转换函数。** 运行本页转换函数，加入缺失回答、错误角色和不完整轮次，检查函数是否明确报错。完成这一步得到的是格式转换检查；要评价微调效果，还需准备对应权重和环境，执行训练、重载与独立测试。部署与资源验收见[第 8 章部署实验](../../08_llm_engineering/extensions/inference_deployment.md)。

---

**返回：** [第 6 章：LLM 应用](../README.md)
