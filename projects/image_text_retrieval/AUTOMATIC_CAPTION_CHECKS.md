# 自动信号优先，人工只抽查疑点

## 先检查程序能确定的内容

本批不再要求人工逐条填写全部30个视图。先对已保存的输出检查结束标记、上限触发、空文本、三轮稳定性与重复三词片段，再用缓存CLIP检查整体图文匹配。人工材料保留为可选抽查，未检查的事实仍为 `not_reviewed`；自动检查通过不等于事实正确。

| 名义预算 | 空输出 | 稳定图片 | 达上限且无结束标记 | 重复三词片段提示 | 平均CLIPScore-style |
|---|---:|---:|---:|---:|---:|
| 64 | 0/10 | 10/10 | 4/10 | 2/10 | 0.824280 |
| 256 | 0/10 | 10/10 | 6/10 | 0/10 | 0.856547 |
| 1024 | 0/10 | 10/10 | 6/10 | 1/10 | 0.850939 |

这些比例的单位是10张图，不是30次重复调用。重复提示具体是 `player in a`：低档图片872、885和高档872中出现。描述两名运动员时可以自然重复这一短语，因此它是检查线索，不是已经证实的退化循环。达到长度上限也不直接判句子不完整，需检查结尾是否已表达完整意思。

## 图文分数怎样得到

沿 [CLIPScore原始代码](https://github.com/jmhessel/clipscore)的形式，给描述加 `A photo depicts ` 前缀，用归一化图文向量余弦计算 `2.5 * max(cosine, 0)`，不再乘100，也不使用CLIP的logit温度。本次复用固定 `openai/clip-vit-base-patch32` safetensors、CPU FP32和Hugging Face处理器，使用与原实现不同的软件路径，明确称为CLIPScore-style，不宣称官方逐位复现。

图片使用已核对哈希的复核缩放PNG，不换成清晰原图。CLIP处理器会再次缩放／中心裁剪到224，并可能丢弃边缘；不同预算因此还经过同一个评价器的重采样。文字超过CLIP上下文时直接报错，不静默截断。本批全部30条均成功编码，不下载新权重、不重新生成描述。

完整逐图分数和程序提示见 [automatic_caption_results.json](automatic_caption_results.json)，原始报告在 `outputs/generation_auto_checks01/report.json`。保存来源报告、PNG映射及执行代码哈希，模型版本和运行库信息在 `clip.metadata` 中。均值只描述该批数据，未给置信区间、通用优劣或采用门槛。

中档在本批的均值较高，但CLIP匹配不能逐条核验“头转向左”“正在跑”等关系或动作，也不能证明中档最优。既有图库已用于观察，不能看完分数再选预算并当作独立测试成绩。

## 怎样减少人工工作

需要决定采用哪档预算时，按[质量验收方案](CAPTION_QUALITY.md)先固定任务、独立划分、参考指标与质量下限；本页保存的机械信号和匹配分数用于定位问题，不直接产生采用结论。

先读自动报告，只对任务相关疑点抽查，例如上限导致表达不完整、重复片段疑似循环、同一图片在三档中的对象或关系明显变化。可以只选少量案例解释，不计算由这种定向抽样得出的总体准确率；没有抽查则明确事实未验证，不阻塞其余教程学习。无需把全部匿名材料填完，不增加评审大模型、数据集或实验分支。

本轮没有追加人工判断，也不覆盖已有BLIP引导式复核。检查原图事实与检查低细节可见证据是两个问题；实际查看时应根据当前视图，不能用原图记忆补证据。

## 怎样复现

只做文本和协议检查不加载模型；输出目录必须是新目录：

```bash
python -m projects.image_text_retrieval.automatic_caption_checks \
  --output-dir projects/image_text_retrieval/outputs/automatic_text_reproduce
```

加图文评分需先准备 [已核对的复核包](GENERATION_BUDGET_REVIEW.md)，仍只读本地缓存：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python \
  -m projects.image_text_retrieval.automatic_caption_checks --run-clip \
  --packet projects/image_text_retrieval/outputs/generation_budget_review01 \
  --output-dir projects/image_text_retrieval/outputs/automatic_clip_reproduce
```

默认文本入口不加载权重；评分入口的耗时不是生成性能测量。教程的闭环是实际输入 → 任务输出 → 自动质量信号与资源 → 可选疑点解释，而不是不断增加人工标注任务。
