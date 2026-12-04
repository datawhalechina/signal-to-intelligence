# 固定生成样本的独立事实复核

本批复核固定图片 285、785、872 的原图与低细节输入，共 6 个视图、12 条 FP32／INT8 描述。材料已由既有报告生成。现已补充 [reviewer_01 的引导式人工复核](CAPTION_REVIEW_RESULTS.md)，完全独立的人工复核仍待完成；准备材料不等于完成独立复核。

## 先核对输入与输出，再隐藏精度配置

[`prepare_caption_review.py`](prepare_caption_review.py)不运行模型、不联网下载。它先复用工作站报告比较，核对模型、处理器、解码、线程、主机与测量协议；再检查清单、参考报告、源图哈希和变换后像素。选中的输入若在重复运行中出现不同输出，程序会拒绝生成，避免只挑一条较好的描述。

图片按冻结参考的 ID 升序选择前三张，不按错误或量化差异挑选。先展示全部低细节输入，再展示原图，减少先看到原图对退化视图判断的提示。每个视图的两条原始描述随机对应 A/B，固定种子便于重建，原句不改写。该安排只隐藏精度配置，不代表双盲研究、随机抽样或评价者之间已经独立。

```bash
python -m projects.image_text_retrieval.prepare_caption_review \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 \
  --reference-report projects/image_text_retrieval/outputs/caption_run02/captions.json \
  --fp32-report projects/image_text_retrieval/outputs/workstation_fp32_compare01/workstation_benchmark.json \
  --int8-report projects/image_text_retrieval/outputs/workstation_int8_compare01/workstation_benchmark.json \
  --limit 3 --seed 42 \
  --output-dir projects/image_text_retrieval/outputs/caption_review_reproduce
```

前序数据与两组运行报告需要已在本地。使用尚不存在的目录；本机首次材料位于 `outputs/caption_review01/`。源运行配置和报告身份见 [FP32／INT8 对照](WORKSTATION_INT8.md)，本批脚本不覆盖这些报告。

首次材料已重新读取并核对 6/6 个 PNG 的像素身份，12 个判断字段全部为空。初始私有记录的 SHA-256 为 `6255d44c5ba0cf8123a1888acc79b329342b4ac67a4b11a4fb19f9664b877206`；这记录材料身份，不是质量成绩。

## 只把 review 目录交给审阅者

```text
caption_review01/
├── review/                 # 可以交给审阅者，本地打开 review.html
│   ├── review.html         # 当前输入视图与 A/B 原始描述
│   ├── responses.json      # 空白事实判断、遗漏与审阅者记录
│   └── images/             # 与参考像素一致的 6 个 PNG 视图
└── private_key.json        # 精度映射、源报告哈希和图像身份，组织者保管
```

审阅期间不提供 `private_key.json`、原运行报告、参考描述或已有助手意见。尽量由未参与配置选择、未看过已有检查结论的人员填写；若已接触这些信息，应在独立复核记录中说明。图片仅用于本地复核，不提交到仓库，传播和使用仍须遵守数据许可。

## 根据当前视图逐条填写，不预填正确答案

在 `responses.json` 填写 `reviewer`（审阅者代号）与 `reviewed_at`，对每个视图的 A/B 描述分别操作：

1. 将对象、属性、动作、关系拆成事实，在 `claims` 中逐条添加 `text`。
2. `verdict` 选择“支持”“矛盾”或“无法核实”，并在 `evidence` 写出当前图像中的依据；看不清不能直接判为矛盾。
3. 在 `omissions` 记录可见且与描述任务有关、但未提到的信息。先在 `notes` 说明本次要求描述哪些信息，避免事后按输出增加要求。
4. 不从人物外观确定身份、性别或意图；单帧不能确认的动作过程标为无法核实。评价低细节输入时，不用原图记忆代替当前可见证据。

模板示意，字段值由审阅者填写：

```json
{
  "text": "待核对的一条原子事实",
  "verdict": null,
  "evidence": ""
}
```

默认 `review_status` 全部为 `pending`，`verdict` 全部为空。每个视图的两条描述均检查完毕后，再把该视图状态改为 `completed`；全部视图检查完毕才更新顶层状态。已有助手判断不自动导入，不将未填写项计为通过。

## 完成复核后再连接精度与资源结果

组织者保存审阅者原始文件，再用私有映射关联 A/B 与 FP32／INT8。先逐条整理支持、矛盾、无法核实和遗漏；有分歧时保留两份判断与依据，再记录仲裁过程，不覆盖原始意见。

本批只覆盖 3/10 张图，不能报告整组事实准确率或从这些样本反推采用阈值。当前没有事先约定总体质量达标线；即使这几张复核完成，也不能单凭它们采用 INT8。先记录观察到的质量与资源取舍，扩大评价或设定任务门槛时另行冻结方案。音频—文本编码器对照继续沿既有音频项目建设，不需要等待把本批图片包装成新项目。
