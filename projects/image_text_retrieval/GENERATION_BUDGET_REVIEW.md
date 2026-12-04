# 三档生成输出：怎样复核当前视图中的事实

## 这批材料包含什么

当前采用“自动检查为主、人工仅抽查疑点”的流程，见 [自动评价信号](AUTOMATIC_CAPTION_CHECKS.md)。不要求填完30条才能继续学习；本页的全部材料保留为可选检查工具。未人工检查的事实继续标记未验证，不能由自动分数代填。

现已为 [三档预算实验](GENERATION_BUDGET_RESULTS.md)准备10张图片的全部三档视图，共30条原始描述。固定使用种子42打乱顺序，编号为case-001至case-030；不按句子好坏选样，不显示预算、延迟和显存。所有事实、遗漏、完整性和重复判断均留空。材料准备没有运行模型或产生质量分数。

每个描述对应自己的实际缩放视图，而不是三条描述共用原图。脚本逆转slow处理器的patch排列，将归一化RGB还原为可显示的8位PNG；每张PNG重新送入同一处理器、关闭再次缩放后，所得归一化patch张量与本次复现的原图预处理张量逐元素一致，30/30通过。复现已核对源图、处理器文件哈希、Transformers版本、网格与报告身份；原计时报告没有逐图保存输入张量哈希，因此这是固定处理管线的重建验证，不是对当时GPU输入字节的事后直接比对。

每个输入的三轮文本与token ID都相同，诊断输出也一致，才使用其原始描述。达到32-token上限且没有结束标记的条目单独提示，不替模型补完句子。不同视图的尺寸、细节与输出仍可能透露档位，仅隐藏预算标签不能称为完全盲评。

## 怎样打开和交付

首次生成的本地材料为：

```text
outputs/generation_budget_review01/
├── review/
│   ├── review.html
│   ├── responses.json
│   └── images/              # 30张PNG
└── private_key.json         # 组织者保管，不交给审阅者
```

本机浏览器可打开：

```text
file:///data/signal-to-intelligence/projects/image_text_retrieval/outputs/generation_budget_review01/review/review.html
```

浏览器若不在工作站上，下载整个 `review/` 目录再打开HTML，不能只下载页面。图片和原始记录不提交Git，使用及交付遵守原COCO许可。审阅期间不要打开私有映射、结果表、资源成绩或此前助手意见。

## 每条描述如何填写

先在 `responses.json` 写明审阅者、日期、已接触材料和任务要求。本批任务是根据当前视图，用一句话描述可见对象及空间关系；没有预设必须覆盖的完整对象清单。随后依次检查：

1. 将对象、属性、动作、关系拆成原子事实，填写支持、矛盾或无法核实，并写当前视图证据。看不清不直接判错。
2. 遗漏单独记录；没有系统检查则保留pending，空列表不代表没有遗漏。
3. `completeness` 记录句子是否完整以及截断影响；达到上限不自动等于句子不完整，提前结束也不自动说明完整。
4. `repetition` 记录有无可见重复及原文例子，不根据短句或流畅度猜测事实质量。

人物性别、身份与意图不凭外观作确定判断。其他清晰视图或原图不能补充当前低细节视图证据；如有提前浏览或助手引导，应在 `prior_exposure` 说明。不导入此前BLIP判断，也不将30条输出当作30张独立图片。

这批视图已有部分句子在实验结果中公开。希望独立复核时，应请未看过这些结果的人填写；同一人对同一图片多个视图的记忆影响无法由随机顺序完全消除。可以分批填写，但不要据前一批结果改变后续判断规则。

首次材料已检查30/30个PNG哈希及处理器往返一致性，30条事实、完整性与重复判断均未填写，私有文件未放入交付目录。初始 `private_key.json` 的SHA-256为 `f609a8b53aa418b9bc34fe9d770dcd02ca7f0d78975646e0c7dfd6ae2a85e76f`；该哈希仅标识材料，不代表复核通过。

## 如何重新生成材料

不加载权重，只需已缓存的处理器、图像和原报告，使用与实验一致的Transformers4.57.1环境及新目录：

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/yulinlin/anaconda3/envs/llm_vllm_cu128/bin/python \
  -m projects.image_text_retrieval.prepare_budget_review \
  --snapshot data/external/model-cache/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --output-dir projects/image_text_retrieval/outputs/generation_budget_review_reproduce
```

图像身份、输入重建、配置映射和脚本哈希保存在私有记录中。审阅后先保留原始判断，再揭示预算；逐图比较事实、遗漏及截断影响，不单凭小样本或更低延迟选择预算。
