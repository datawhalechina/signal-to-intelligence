# 7.5 多模态应用与指标

**核心问题：** 图像描述、视觉问答和图像检索分别输出什么，又该如何评价？

同一张熊的图，可以请模型写一段描述、回答「熊看向哪里」，也可以用「一只棕熊」去图库里找它。描述要逐条核对事实，问答要看给出的答案是否正确，检索要看这张图排在第几位。

---

## 图像描述

同一图像可以有多种正确描述。CIDEr 等指标比较生成文本和参考描述；要判断「熊看向哪里」是否写对，仍需回到模型实际看到的那张图。

<span id="caption-replay"></span>
<span id="实践-图像细节减少后-生成描述怎样变化"></span>

### 实践：回放同一张图的两档 Qwen 视觉预算

保持图片和提示相同，只改变 Qwen 的视觉预算。图 285 在 [三档预算记录](04_high_resolution.md#generation-budget-case)中有这两个输出：

| 预算 | 描述中的说法 | 输出 token 数 | 有结束标记 |
|---|---|---:|---|
| 64 | 熊看向相机 | 25 | 有 |
| 256 | 熊把头略微转向左边 | 24 | 有 |

两条都有结束标记。视线和头部方向是不同属性，要分别对照模型当时看到的视图；手里没有对应输入视图时，将该项记为「未核实」。

在仓库根目录运行下面的命令，复算已保存的描述。无需下载模型或图片：

```bash
python -m projects.image_text_retrieval.automatic_caption_checks \
  --output-dir projects/image_text_retrieval/outputs/ch07_caption_checks_01
```

复跑时换一个输出目录。打开 `report.json`，按 `image_id` 对齐两档：看 `text` 读描述，看 `ends_with_eos` 查结束标记；若 `limit_without_eos` 为真，说明用满输出额度却没生成结束标记。已有图文匹配分数见[自动检查报告](../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md)。

**按需检查类别词：** 有本地实例标注包时，可做[对象词回放](../../projects/image_text_retrieval/CAPTION_QUALITY.md#用旧描述演练对象词匹配)。例如标注类别是 `person`、描述却写 `skier`，程序可以提示两者可能对应，但不能确认正在描述图中的哪一个人或做什么动作。未找到词面匹配也只记为待核实。

需要选配置时，再按[独立评价说明](README.md#independent-evaluation)确定要核验的事实、开发／测试划分和质量下限；十张已有样本用于讲解，不作为选型后的独立测试集。同一配置的设备资源可到 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources) 比较。

<span id="可选-准备数据与缓存权重后复现-blip"></span>
<span id="blip-input-detail"></span>

#### 可选：用 BLIP 比较同一网格下的原图与低细节图

[BLIP 实验](../../projects/image_text_retrieval/CAPTION_GENERATION.md)对固定 COCO 清单的前 10 张图分别生成描述。每张图有原图和低细节图两种输入：低细节图先缩至最长边 32 像素，再恢复尺寸。两组都进入 384×384 网格，比较的是同一网格下丢失细节的影响；Qwen 的对照则改变了视觉预算和实际占用的视觉位置。

**只看已有结果：** 直接读 [BLIP 的历史结果](../../projects/image_text_retrieval/CAPTION_GENERATION.md#首次真实生成结果)和[前三图的引导式人工观察](../../projects/image_text_retrieval/CAPTION_REVIEW_RESULTS.md)。后者不是对 20 条描述的独立盲评。

**重新生成：** 按项目说明准备数据清单、图片与锁定权重。以下命令从本地缓存加载 BLIP 并生成新输出；每次使用新的输出目录：

```bash
python -m projects.image_text_retrieval.caption_generation \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 --limit 10 --long-edge 32 \
  --output-dir projects/image_text_retrieval/outputs/caption_reproduce
```

运行后查看新目录下的 `captions.json`，按图片配对比较原图和低细节视图的描述。找出一处可能的属性遗漏或新增描述，再回到模型实际看到的那张视图核对。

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

如果在比较画面大小，逐档记录处理后的图像尺寸、视觉位置数和任务得分；分数变动时，回看原图和对应输出。

## 示例：为图像描述、问答与检索列出指标和错误类型

![多模态应用与验收](../../assets/ch07_multimodal_applications.png)

*图 7.5-1：图像描述、视觉问答和图像检索的输入、输出、评价指标与典型错误。*

**代码文件：** [`code/ch07_multimodal_llm/multimodal_applications.py`](../../code/ch07_multimodal_llm/multimodal_applications.py)

```bash
python code/ch07_multimodal_llm/multimodal_applications.py
```

<span id="本节小结"></span>

---

**扩展阅读：** [多模态组件怎样传递区域、文本与来源](extensions/multimodal_applications_advanced.md)
**下一节：** [7.6 多模态案例与评测](06_case_studies.md)
