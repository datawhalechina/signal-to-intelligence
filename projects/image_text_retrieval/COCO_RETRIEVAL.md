# COCO 图文检索：从规则属性走向预训练编码器

本实验在真实图片与人工描述上检查双编码器检索。它复用合成项目的双向指标，不训练 CLIP，也不生成回答。

**当前状态：** 已完成 50 张图片、250 条描述的首次真实 CLIP 推理，并由助手检查三个错误查询，见[结果报告](COCO_RESULTS.md)。测试中的小型假数据只检查实现，不是 COCO 子集或 CLIP 输出。

## 为什么选择 COCO 2017 Captions

一张图有多条人工描述，适合检验多正样本评价，也能与教程现有 COCO 目标检测项目对照。两个项目的选样规则不同，不应直接比较成绩。

数据来源和使用条件分别记录：

- [官方数据入口](https://cocodataset.org/#download)：从 `annotations_trainval2017.zip` 解出 `annotations/captions_val2017.json`，不要用目标检测标签替代描述标注。
- [官方格式](https://cocodataset.org/#format-data)：按 `image_id` 关联图片和全部参考描述，不把文本行号当作正确匹配位置。
- [官方使用条款](https://cocodataset.org/#termsofuse)：标注为 CC BY 4.0；图片版权不属于 COCO，需遵守对应 Flickr 条款。不能把标注许可推广到所有图片。

默认从许可记录为 **CC BY 2.0 或 CC BY-SA 2.0**、至少有五条描述的图片中，按 image ID 升序选前 50 张。保留每张图的许可 URL、Flickr 来源、描述 ID 和文件哈希。这是按上游元数据筛选，不是替使用者完成法律审查。数据与权重不提交到教程仓库，公开报告默认只保存 ID、指标和必要错误文字，不重新分发图片。

## 准备标注与冻结评价图库

首次需要从官方入口另行下载约 241 MiB 的标注压缩包。可使用同一 COCO 存储桶的 [S3 HTTPS 地址](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip)；若图片域名出现证书不匹配，保留证书校验，使用该存储桶地址。图片准备脚本也使用此地址。脚本不会自动下载或解压整个标注包，也不要求下载完整图片压缩包。将描述标注放到下列位置后运行：

```bash
python -m projects.image_text_retrieval.prepare_coco \
  --annotations data/external/coco/annotations/captions_val2017.json \
  --images-dir data/external/coco/val2017 \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --limit 50 --download-images
```

`--download-images` 显式允许下载选中的图片；已有图片可复用，去掉该参数则完全离线检查。脚本拒绝替换不同的已冻结清单，改变图库时应使用新清单文件名。

清单记录完整标注文件和每张图片的 SHA-256。复现时给出首次记录的 `--annotation-sha256 <值>`，并使用同一份清单；推理前再次核对图片哈希。首次计算的哈希只冻结当前拿到的文件，不是官方提供的签名或校验背书。正式发表实验记录时一并保留清单、报告及二者哈希。

这 50 张图片只构成**评价图库**，没有建立训练集。[冻结 CLIP 的投影训练](REAL_ALIGNMENT.md)另建数据池，同一图片及其所有描述进入同一组，并检查重复图片；不能用这份测试图库选训练配置。

## 固定模型版本进行双向检索

安装仓库的可选视觉依赖：`pip install -e ".[vision]"`。默认使用 CPU float32 和模型默认图像预处理，不添加提示模板、不截断长描述。模型与处理器固定为：

- 模型：[`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)。
- 修订：`e4b57025458bf5454b0de44068e7cdce28218bc9`，使用 safetensors 权重；仍需阅读对应模型卡与使用条件。

首次运行显式允许模型下载，权重约 605 MB：

```bash
python -m projects.image_text_retrieval.real_retrieval \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 \
  --batch-size 8 --allow-model-download \
  --output-dir projects/image_text_retrieval/outputs/coco_clip_run01
```

后续去掉 `--allow-model-download`，只用缓存；模型默认缓存到 `data/external/model-cache/`。每次使用新输出目录，保留旧报告。

## 检查排名、错误与实验范围

`real_retrieval.json` 保存：

1. 固定清单哈希、模型修订、依赖版本、预处理与输入数量。
2. 真实编码器与固定随机分数对照的双向 Recall@1/5/10、MRR、mAP 和排名。
3. 两个方向的失败数量、首个相关项排名和错误文本/图片 ID。
4. 图像与文本嵌入形状，以及一次 CPU 编码耗时；不把它当成延迟基准或设备峰值内存测量。

先核对相似度矩阵形状：50 张图片对应至少 250 条描述，因此不是方阵。每张图有多个正文本，每条文本的标注正图只有一张；另一些图片可能也符合描述，但未被 COCO 标为相关，需要人工检查此类假负例。

选三个失败样本，分别判断：是否遗漏局部属性、描述是否含糊、排序是否把语义相近图片排在前面。不要把每个非标注匹配都认定为模型错误，也不要仅凭相似度高就认定匹配正确。

这个小型许可筛选图库不是官方 COCO 检索基准；模型预训练数据与图库的重叠未知，结果不能证明未见数据泛化。回到 [7.1](../../docs/07_multimodal_llm/01_vision_language.md)时，比较它与合成属性实验所能回答的问题，而不是直接比较两个数据集的 Recall 数值。
