# 7.5 多模态应用与指标

**核心问题：** 图像描述、视觉问答和图像检索分别输出什么，又该如何评价？

---

## 图像描述

图像描述接收图像，输出自然语言描述；内部编码与生成路径见 [7.3](02_qwen_vl.md)。本节先确定输出怎样评分，再用固定生成模型检查描述中的图像依据。

CIDEr 等参考指标比较生成文本与参考描述，但同一图像可以有多种正确说法。还应回到输入图像，逐项核对对象、属性、数字、空间关系与遗漏。

### 实践：图像细节减少后，生成描述怎样变化

[BLIP 图像描述实验](../../projects/image_text_retrieval/CAPTION_GENERATION.md)使用固定COCO清单的前10张图，固定模型与解码，对原图和低细节版本各生成一句话。低细节版本先缩至最长边32像素再恢复尺寸，两组均输入384×384网格，单独观察细节损失对描述的影响。

先选择不需要权重与原始图片的离线路线，回看 Qwen 的保存输出并复算文本信号：

```bash
python -m projects.image_text_retrieval.generation_budget
python -m projects.image_text_retrieval.automatic_caption_checks \
  --output-dir projects/image_text_retrieval/outputs/ch07_caption_checks_01
```

第二条命令要求新的输出目录；复跑时更换末尾编号。它默认只检查结束标记、长度上限与重复片段，不加载 CLIP 或重新生成句子；结果保存在该目录的 `report.json`。已有的图文匹配评分另见[自动检查报告](../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)。

完成标准：选两档预算，保存同一张图的两条描述、输出长度与机械标记，指出一个仍需图像证据核对的事实。没有相应输入视图时保留该事实未验证；资源比较继续使用同一批 Qwen 记录进入 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)。

#### 可选：准备数据与缓存权重后复现 BLIP

以下命令实际加载模型并生成输出，不是保存结果回放。按 BLIP 项目说明准备数据清单、图片与锁定权重，再运行：

```bash
python -m projects.image_text_retrieval.caption_generation \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 --limit 10 --long-edge 32 \
  --output-dir projects/image_text_retrieval/outputs/caption_reproduce
```

先按项目说明准备权重，命令只读取缓存。比较20条保存输出，找出一个属性遗漏或新增场景描述，回到相应输入视图核对依据。可参考 [前三图的引导式人工观察](../../projects/image_text_retrieval/CAPTION_REVIEW_RESULTS.md)；评价来源和覆盖范围在结果页说明。

对 [Qwen三档生成](03_high_resolution.md#generation-budget-case)，先用[自动检查](../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)查看结束标记、重复片段和整体图文匹配，再按疑点选择少量事实抽查。自动匹配分数不核验每个动作与关系，未抽查事实保留未验证状态。

需要从观察进入配置选择时，按[质量验收方案](../../projects/image_text_retrieval/CAPTION_QUALITY.md)固定任务相关对象、开发／测试划分与质量下限，再把同一配置的质量记录交给第 8 章比较资源。十张已有样本继续用于讲解，不作为选型后的独立测试集。

## 视觉问答

视觉问答输入图像与问题，输出文本答案。错误可以分为：

```text
感知错误：没有识别对象、文字或位置
对齐错误：问题没有对应到正确图像区域
推理能力错误：感知正确，但计算或结论错误
```

开放式 VQA 可以使用准确率、规范化匹配或人工评价；文字密集任务还应单独报告 OCR 相关错误。高分辨率可能改善小文字可见性，但也增加视觉 token，且不能自动修复推理能力错误。

先为所选问答任务规定答案标准和错误代价，再分别检查读取、定位与计算结果。

## 图像检索

双编码器按相似度给候选排序，归一化与对比目标见 [7.1](01_vision_language.md)。评价前固定候选库、相关性定义和并列分数处理；多正样本不能只检查相似度矩阵的对角线。

检索常报告 Recall@k，也应记录索引规模、查询延迟、语言/类别分组和失败样本。多模态 RAG 还要逐条核对回答中的事实与召回的图像、文本或表格。

## 按描述、问答和排序输出选择评价指标

| 任务 | 输入 → 输出 | 主要指标 | 必查错误 |
|---|---|---|---|
| 图像描述 | 图像 → 文本 | CIDEr 类指标、事实核验 | 幻觉、遗漏、属性错误 |
| 视觉问答 | 图像 + 问题 → 答案 | 任务准确率、分组错误率 | 感知、对齐、推理能力错误 |
| 图像检索 | 查询 → 排序列表 | Recall@k、MRR、延迟 | 相关项漏召回、偏置 |

比较模型时固定数据集版本、图像预处理、提示词、解码参数和硬件条件。

## 示例：为图像描述、问答与检索列出指标和错误类型

![多模态应用与验收](../public/assets/ch07_multimodal_applications.png)

*图 7.5-1：图像描述、视觉问答和图像检索的输入、输出、评价指标与典型错误。*

**代码文件：** [`code/ch07_multimodal_llm/multimodal_applications.py`](../../code/ch07_multimodal_llm/multimodal_applications.py)

```bash
python code/ch07_multimodal_llm/multimodal_applications.py
```

---

## 本节小结

- 图像描述检查描述依据，VQA比较问题答案，检索评价候选排名。
- 自动指标需要配合错误分类和原始样本复核。
- 分辨率、视觉 token 和任务质量应在同一实验配置下共同记录。

---

**扩展阅读：** [多模态组件怎样传递区域、文本与来源](extensions/multimodal_applications_advanced.md)
**下一节：** [7.6 多模态案例与评测](05_case_studies.md)
