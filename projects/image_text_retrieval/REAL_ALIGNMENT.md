# 冻结 CLIP 特征上的图像投影训练

本实验接续 [COCO 检索](COCO_RETRIEVAL.md)，回答：保持图像/文本编码器不变，只训练一个线性图像映射，独立测试排名会怎样变化？这是投影适配，不是重新训练 CLIP 或多模态生成。

## 先隔离旧图库，再固定训练规则

原来 50 张图片的评价清单作为保护图库，不进入新训练、验证或测试。沿用其标注版本与许可筛选规则，从其余图片按 ID 升序取 60 张，保留每张图全部描述。准备脚本校验保护清单的本地图片哈希，排除图片 ID 和相同字节内容；训练前再次核对清单身份与关联描述 ID。

```bash
python -m projects.image_text_retrieval.prepare_coco \
  --annotations data/external/coco/annotations/captions_val2017.json \
  --annotation-sha256 afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9 \
  --images-dir data/external/coco/val2017 \
  --exclude-manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --manifest projects/image_text_retrieval/outputs/coco_alignment_pool.json \
  --limit 60 --download-images
```

去掉 `--download-images` 则仅检查缓存。清单不覆盖不同的已有内容。数据与权重的许可条件沿用 [COCO 实验说明](COCO_RETRIEVAL.md)，不随教程许可改变。

本轮在运行前确定：种子 42，按图片分为 40/10/10；一图全部描述保持同组，跨组的大小写/空白规范化后相同描述会报错，需检查数据并冻结新清单，不能看测试成绩再换划分。尚无近重复图像检测，不能将字节去重等同于语义去重。

## 从未更新的共享空间开始

图像和文本均由固定修订 CLIP 编码，归一化后保持冻结。图像侧 W 初始化为恒等矩阵，文本侧不更新；这保留预训练空间作为基线，不像合成实验那样先旋转坐标。512 维特征时 W 有 262144 个参数，小数据下仍可能过拟合。

训练目标复用已有的等权多正样本对称交叉熵；完整训练集作一个矩形批次，每图对应其全部描述。初始规则为 50 次更新、学习率 0.01、温度 0.2，未做超参数搜索。用验证集自身的图片/描述候选集计算验证损失，在第 0—50 步中选最小者；并列时保留较早一步，因此可以选中未更新基线。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 python \
  -m projects.image_text_retrieval.real_alignment \
  --manifest projects/image_text_retrieval/outputs/coco_alignment_pool.json \
  --protected-manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 \
  --validation-count 10 --test-count 10 --seed 42 \
  --steps 50 --learning-rate 0.01 --temperature 0.2 --batch-size 8 \
  --output-dir projects/image_text_retrieval/outputs/coco_alignment_reproduce
```

先按 COCO 说明缓存权重，再离线运行。本命令保留旧输出，需使用尚不存在的目录。默认使用缓存中的固定 CLIP 修订和 CPU float32；模型版本、库版本和编码范围由报告记录。

## 选步后才检查测试图库

每份划分只用自身图片与全部描述评价；10 图测试集通常对应 50 条描述。该图库与首次 50 图/250 描述不同，不能直接把两次 Recall 数字相减作为训练收益。

报告对比同一测试图库上的恒等映射与验证选中的 W，保存双向 Recall@1/5/10、MRR 与 mAP、损失历史、选中步数、分组 ID 和参数变化。`features.npz` 留存冻结特征、关联矩阵与分组，`selected_weight.npz` 留存选定参数，报告记录二者及数据清单哈希。数据和输出目录被 Git 忽略，应本地归档，不重新分发图片。

若验证损失降低但测试排名下降，应保留结果，区分验证目标与检索指标的差异；若选中第 0 步，则只说明本次选择规则未支持更新。不据小图库结果证明泛化、生成能力或设备性能。

## 首次真实特征训练结果

已完成真实 CLIP 编码和投影训练。实际为 40 图/200 描述训练、10 图/51 描述验证、10 图/50 描述测试；保留所有描述，因此不强制每张图恰好五条。

环境为 Python 3.11.5、NumPy 1.26.4、PyTorch 2.5.1+cu121、Transformers 4.53.2、Pillow 9.4.0，实际使用 CPU float32 与 slow 图像处理器。CLIP 修订为 `e4b57025458bf5454b0de44068e7cdce28218bc9`。首次报告在 `outputs/coco_alignment_run01/`；补充逐查询排名记录并显式固定 slow 处理器后，以同一数据和配置复跑到 `outputs/coco_alignment_run02/`，损失历史、选中权重和所有测试指标一致。这是记录完整性复核，不是重新选超参数。

| 观测 | 初始恒等映射 | 验证选中映射（第 50 步） |
|---|---:|---:|
| 训练对称损失 | 3.789019 | 3.670465 |
| 验证对称损失 | 2.522384 | 2.458761 |
| 测试图→文 Recall@1 | 1.000 | 1.000 |
| 测试文→图 Recall@1 | 1.000 | 1.000 |
| 测试图→文 mAP | 0.996667 | 0.989333 |
| 测试文→图 mAP | 1.000 | 1.000 |

两方向 Recall@5/10 和 MRR 均为 1，投影参数变化的 Frobenius 范数为 0.243265。第 50 步是本次预算内的最低验证损失点，不能据此推断继续训练必然更好。

Recall@1 没变，图→文 mAP 却下降，原因可从全部正描述的位置核对：

| 测试图片 ID | 初始五条正描述的排名 | 选中映射的正描述排名 |
|---|---|---|
| 20247 | 1, 2, 3, 4, 6 | 1, 2, 3, 5, 6 |
| 25057 | 1, 2, 3, 4, 5 | 1, 2, 3, 4, 6 |

其余测试图片的正例排名位置不变。两个查询仍首位命中，但后续正例被负候选插入，平均精度降低；这说明只看首个命中会遗漏排序变化，不足以判断具体视觉语义错误。样本和图库很小、基线已接近满分，本实验没有显示检索收益，也不据此认定所有投影适配都无效。

## 归档身份与测量范围

以下哈希对应第二次本地报告及其产物；原始文件被 Git 忽略，须本地归档。复跑报告含实测编码耗时，文件哈希不要求与本报告相同，应先核对数据、配置、权重与指标。

| 文件 | SHA-256 |
|---|---|
| 数据池清单 | `cea0c11b7fb81a71c098087be073a74e143c1db832d2126ec1a5701880f5690c` |
| 保护图库清单 | `c2ec67e58e413dc78dad1d11d8fde32f4ab0d580b139d8e350ff90239fd6d028` |
| 冻结特征与划分 | `d66a5573ccb630cfb6bec20d6ef2c05b24dd379e800680d308615f1179044d5c` |
| 选中权重 | `7bba6aed64d5a1079ea4770e8645a6f5b46b2d210deab1cb95231ef88f7b317e` |
| real_alignment.json | `7f13f97d6fab4d6f4df6714ee79f5cd54d58408ffaf47161d47c30d56d130302` |

报告包含分组图片 ID、测试描述 ID、两方向逐查询排名和特征/权重文件哈希。没有训练语言模型、生成回答或测量目标设备峰值内存；编码耗时仅作运行记录，不用作延迟基准。
