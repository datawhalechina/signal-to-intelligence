# 同一批录音：信号特征原型与音频—文本编码器

这个对照接续[真实录音基线](REAL_AUDIO_RESULTS.md)，比较两种建立匹配的方法：原型基线先识别四个类别，再把类别分数赋给固定文字；CLAP 分别编码录音与文本，再比较向量相似度。已在同一清单上完成真实运行和一次离线复跑；协议先于模型运行固定，以下成绩不来自测试夹具。

## 运行前固定数据、文本和评价

- 复用原清单：狗、雨、时钟滴答、电锯，共 160 条；folds 1—3 训练 96 条、fold 4 验证 32 条、fold 5 测试 32 条。程序重新校验全部录音与来源隔离，清单和旧报告身份必须一致。
- 原型基线沿用验证集选中的全局频带特征，不重新拟合或更换配置。CLAP 不在这些录音上训练，也不用验证或测试成绩选择模板；两者获得监督和预训练资源的方式不同，比较的是完整匹配方法，不是单个编码器的纯因果消融。
- 沿用 `real_baseline.TEXTS` 的八条英文文本：每类两个固定模板 `the sound of {}` 与 `a recording of {}`。不新增类别、动作细节、否定句或按错误重写描述。
- 两种方法均用 32×8 分数矩阵；每条录音有两个同类正文本，每条文本有八条同类正录音。复用双向 Recall@1/3、MRR、mAP；分类按同类两条文本的平均分数选类别。
- 两个模板分别报告分类结果与预测变化数，不按测试成绩选较好的模板。原型基线给同类两条文本相同分数，其措辞变化数为零是构造结果，不代表语言鲁棒性。

候选模型固定为 [LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused)。它从音频时频表示与文本分别形成投影向量，接口见 [Transformers 4.53.2 文档](https://huggingface.co/docs/transformers/v4.53.2/en/model_doc/clap)。使用官方仓库自动转换的 [safetensors 修订](https://huggingface.co/laion/clap-htsat-unfused/commit/79b58ed25fc00386262a2bea4b19fd21dc4310a0) `79b58ed25fc00386262a2bea4b19fd21dc4310a0`，不是随运行变化的 main 分支；模型卡标注 Apache-2.0，录音继续遵守原数据许可。

## 实际重采样，而不是只修改采样率标记

原录音为单通道 PCM16、44.1 kHz、五秒。`read_pcm16` 转为浮点波形后，使用 `resample_poly(160,147)` 得到 48 kHz、240000 个样本，再交给处理器。原型基线仍使用自己的 16 kHz 特征流程；不同模型保留各自规定的前处理，不要求共用同一张频谱。

CLAP 处理器固定 `truncation="rand_trunc"`、`padding="repeatpad"`，将这批五秒输入重复填充到检查点要求的十秒长度；此处没有超过上限的片段，不发生随机裁剪。不把该重复当作新增的真实事件，也不由全局向量推断事件发生时间。模型保持 CPU float32、冻结参数、eval 模式，比较归一化投影的余弦相似度，不把分数当概率。

## 可选运行入口，不改变默认离线实验

[`real_encoder.py`](real_encoder.py)默认只使用本地模型缓存；首次准备权重需要显式增加 `--allow-model-download`。权重约 614 MB，必须匹配官方文件 SHA-256 `abba8294f0c63d00eb3f8d998dacd16177cc5860cad3a11618e7f361a75587fe`。只加载 safetensors，不回退到 pickle 权重，也不要求升级已有全局环境。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
python -m projects.audio_event_detection.real_encoder \
  --dataset-root data/external/esc10-four-class \
  --manifest projects/audio_event_detection/outputs/esc10_manifest.json \
  --baseline-report projects/audio_event_detection/outputs/real_baseline.json \
  --threads 2 --batch-size 1 \
  --output-dir projects/audio_event_detection/outputs/clap_comparison_reproduce
```

可选环境需要 PyTorch、Transformers 4.53.2、huggingface_hub、safetensors 及原有 NumPy/SciPy；沿用已验证的隔离视觉环境时，无需为音频解码再装 librosa，WAV 由标准库读取。使用新输出目录。程序先保存协议，再加载模型；失败时保留目录供排查，下一次使用新目录。

首次允许下载时，去掉命令中的 `HF_HUB_OFFLINE=1`，增加 `--allow-model-download`；不要在 offline 环境变量仍为 1 时期待下载生效。已有缓存后再使用上面的离线命令。

输出包含 `protocol.json`、`comparison.json` 和 `features.npz`：保存固定配置、源报告哈希、全部候选分数、双向指标、分类混淆、错误录音、两个模板的预测，以及音频／文本投影特征。单轮编码耗时只作运行记录，没有预热资源基准，不与原型报告的费用或延迟拼成性能结论。

## 实测：同一批录音上的类别与排名变化

实际使用已有隔离环境：Python 3.11.5、PyTorch 2.5.1+cu121、Transformers 4.53.2、NumPy 1.26.4、SciPy 1.11.1。执行仅用 CPU float32、两条计算线程、一条 interop 线程、批大小 1。音频投影为 32×512，文本投影为 8×512；NumPy 用 float64 归一化、计算余弦并归档，不把这些数组精度混作模型推理精度。

| 指标 | 原型基线 | 固定 CLAP |
|---|---:|---:|
| 分类准确率 | 0.7188（23/32） | 1.0000（32/32） |
| 分类宏平均 F1 | 0.7147 | 1.0000 |
| Audio→Text Recall@1 | 0.7188 | 1.0000 |
| Audio→Text mAP | 0.8313 | 1.0000 |
| Text→Audio Recall@1 | 0.5000 | 1.0000 |
| Text→Audio mAP | 0.6239 | 1.0000 |

原型的九条类别错误在本次 CLAP 输出中都与标签一致。CLAP 没有类别错误可供归因；不能编造失败案例，也不能从本批满分推断时间定位、混合事件或未知类别的能力。原型如何在训练／验证集拟合和选择配置仍见前序基线。

两个模板各自的 CLAP 分类准确率均为 1，预测变化为 0/32；但两种措辞的同类余弦分数最大绝对差约 0.1502。排名没有变化不等于没有读取文字。原型分数的相应差异恒为零，则来自手工类别映射。八条文本属于固定任务，不把这个比较解释成任意同义改写均稳健。

![同一测试集上原型与冻结 CLAP 的分类混淆及双向检索指标](../../assets/ch07_real_audio_encoders.png)

*图：两张混淆矩阵使用相同类别顺序，每行八条测试录音；右图比较相同候选集下的宏平均 F1、双向 Recall@1 与 Text→Audio mAP。CLAP 只使用预训练权重，没有在本批录音上拟合，预训练来源重叠尚未审计。*

由已有报告绘图，不重新编码或评价：

```bash
python -m projects.audio_event_detection.real_report --comparison \
  --report projects/audio_event_detection/outputs/clap_comparison01/comparison.json \
  --output assets/ch07_real_audio_encoders.png
```

## 复跑一致性与本地记录

首次目录为 `outputs/clap_comparison01/`，离线复跑为 `outputs/clap_comparison02/`。两次音频投影、文本投影、余弦分数和原型分数逐元素完全相同，分类、模板对照与双向指标一致；报告中的单轮耗时变化，因此不要求整份报告哈希相同。

| 本地记录 | SHA-256 |
|---|---|
| 两次 protocol.json | `ce1c94e0a4459de5c5dd4e366836227478af89a9b41c31e146d3e6643381fd3f` |
| 首次 comparison.json | `4d531c982bdbb122560e239aa06e881bf8fd6c34ee9005129cb8e92e90fc5708` |
| 复跑 comparison.json | `6201e40d477959d1f0068c6a96ea7bef82550acc17a9812d3514b215b74424b3` |
| 两次 features.npz | `d6dfe7b0c008ab2d6c6b2159385a452f574792e4feacf8af06ac6add07887cfe` |

源清单与原型报告仍分别为 `fc3bec82f2f520140bb59821d9e4d62cc008e0b15612dd00e075d4454b7e83a5`、`641dd19c897cf04464761d8d9b73230866ca04811a8ddc2d7deb5e78031573f1`。运行产物、录音和模型缓存都被 Git 忽略，应本地归档；本页与代码生成的结果图进入教程，不重新分发音频和权重。

## 怎样判断这个对照支持了什么

先比较同一测试集上的类别错误和双向排名，再查看两条文本是否得到不同分数与预测。若 CLAP 改善，只能说明该预训练表示在本次四类匹配中有效；若未改善，保留原结果，不修改测试文本或换检查点后只报告较好的一次。

这仍是固定类别、单 fold 测试，不是自然语言任意查询或开放词汇泛化。现有测试集成绩已在前序基线中报告；本实验是同批数据的方法对照。预训练数据与 ESC 来源的重叠未独立审计，不能因本地 fold 隔离就声称预训练从未见过这些录音。逐条声学原因仍需试听，本入口不生成文字、训练音频编码器或测量端侧功耗。
