# 同一工作站：FP32 与动态 INT8 线性层对照

本实验接续 [CPU 未压缩基线](WORKSTATION_BASELINE.md)，只改变线性层执行精度，检查延迟、进程 RSS 和描述输出变化。模型、COCO 图片、原图/低细节视图、贪心解码与两线程设置保持不变，不根据输出调整量化范围。

## 量化范围与运行前约定

使用现有 PyTorch 2.5.1+cu121 环境的 `torch.ao.quantization.quantize_dynamic`，后端固定为 `x86`，将 `torch.nn.Linear` 换成动态 INT8 Linear。本模型覆盖 170 个线性层，程序保存完整名称并检查转换覆盖；没有支持的层或后端不可用时直接报错，不静默改成较小量化范围。

按 [PyTorch 说明](https://pytorch.org/blog/quantization-in-practice/)，这类方法预先量化权重，在执行时动态量化相关激活。它不是全图 INT8：卷积、嵌入、归一化和其他未转换运算仍为浮点。没有独立离线校准集，不修改原 safetensors，也不把量化后的模块对象当成可跨版本直接加载的发布模型。

本次先重测 FP32，再在新进程测 INT8，避免两个大模型同时驻留而干扰峰值。每个进程仍含 2 次预热、20 视图×3 轮的 60 次串行计时；不同时运行测试或构建。模型加载与 INT8 转换不计入调用延迟，但分别记录时间与内存阶段。

运行前的判断规则：

- 输出与原参考逐条比较，差异只是回归信号，不自动等于事实错误或改善；重复轮次也检查是否一致。
- 资源变化按两种输入分别比较，连同返回 token 数一起看，不把不同输出长度下的时延差直接解释成算子加速比。
- VmHWM 仍是进程生命周期峰值，包含加载和量化转换；另看预热后、计时后的当前 RSS。峰值不能减去一个阶段就当成精确权重内存。
- 没有预设总体事实质量达标线；独立人工复核尚未完成，所以不能仅凭更快或更省内存采用 INT8 替换原配置。

## 复现两组独立进程

先准备原图、模型缓存和 `caption_run02/captions.json`，使用同一个 Transformers 4.53.2 环境。下面命令运行一次，分别用 `float32` 和 `dynamic-int8`，且使用两个新的输出目录：

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 python \
  -m projects.image_text_retrieval.workstation_benchmark \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 \
  --reference-report projects/image_text_retrieval/outputs/caption_run02/captions.json \
  --threads 2 --warmup 2 --repeats 3 \
  --precision dynamic-int8 --quant-engine x86 \
  --output-dir projects/image_text_retrieval/outputs/workstation_int8_reproduce
```

FP32 运行去掉 `--quant-engine`，将 `--precision` 改为 `float32`，同时改用新目录。原有 CPU 基线入口默认仍为 float32。逐条预测、token ID、分位数、RSS、引擎及转换模块名单写入报告，数据与输出被 Git 忽略，需本地归档。

## 实测：延迟降低，但 RSS 没有降低

两组均已完成 60 次计时调用。新测 FP32 与原生成参考的文本/token 均 60/60 一致。INT8 有 9/60 次完全相同，对应 3/20 个输入；其余 17/20 个输入的文本发生变化。两组各自的每个输入在三轮中都保持相同文本和 token ID。

| 输入 | FP32 中位（秒） | INT8 中位（秒） | FP32 p95（秒） | INT8 p95（秒） |
|---|---:|---:|---:|---:|
| 原图 | 1.3832 | 0.3465 | 1.6371 | 0.4151 |
| 低细节 | 1.5360 | 0.3425 | 3.4909 | 0.7491 |

这是本次完整描述调用的测量，不是等长输出下的纯算子加速比。FP32 与 INT8 对同一图像可能生成不同长度的句子；改变长度本身也会影响延迟。

| 内存指标（MiB） | FP32 | INT8 |
|---|---:|---:|
| 测量后当前 RSS | 1528.0117 | 1801.1289 |
| 生命周期峰值 RSS | 1579.9414 | 1874.8906 |

INT8 转换约 0.6692 秒，转换后当前 RSS 约 1755.4219 MiB、历史峰值约 1802.5664 MiB。转换开销不在单次调用时间里，但仍会进入进程生命周期峰值。

本例连测量后的当前 RSS 也更高，不能只用“峰值包含转换过程”解释全部差异。后续[内存映射诊断](MEMORY_DIAGNOSTICS.md)已观察到：原浮点文件映射仍驻留，匿名映射占用增加；匿名区域尚未继续分解为量化打包、工作区与分配器缓存。线性层权重位宽减少，不自动推出实际进程内存同比下降。本批没有保存量化模型文件，不发布文件压缩率；没有功耗、GPU 或端侧结果。

## 输出差异怎样检查，而不是算成错误率

后续已补充 [reviewer_01 的三图人工观察](CAPTION_REVIEW_RESULTS.md)，记录主体误认、场景补充与动作不确定。该轮由助手引导，并已提前浏览原图；它不替代下述完全独立的复核要求，下面的助手意见保留为此前记录。

独立人员可使用[匿名 A/B 复核包](CAPTION_REVIEW.md)，根据相同输入视图填写空白事实记录。不要将下面的助手检查意见一起交给审阅者；材料已准备，独立人工判断尚未完成。

以下优先查看原先固定的前 3 图，沿用相同像素视图。这些是助手基于已有图像的视觉检查，尚未经独立人工复核；不把 17/20 的字符串变化写成 85% 错误率。

| 图片/输入 | FP32 | INT8 | 当前可以判断什么 |
|---|---|---|---|
| 285 原图 | a brown bear sitting in the grass | a brown bear is sitting in the grass | 增加 is，不代表语义错误；坐姿仍缺少充分画面依据 |
| 285 低细节 | a brown bear sitting on top of a wooden table | a dog is sitting in the grass | 主体类别从 bear 改为 dog；源图为熊，但退化视图的可辨信息有限，需单独复核，而非仅由字符串计错 |
| 785 原图 | a woman in a red jacket skiing down a hill | a person skiing down a hill | 省略红色外套，人物称谓更泛；属性遗漏是否影响任务取决于事先规定的描述要求 |
| 872 原图 | a man in a baseball uniform | a man in a baseball uniform running towards a baseball player | 新增跑动及朝向关系，单帧不足以确认全部动作含义 |

没有逐项复核其余七张的图像事实。仅从已保存文本可确认：1296 低细节不再重复 self，却改成了另一句；1000 低细节新出现重复的 `a blur of ...`，返回 30 个 token。这不能说明“重复问题被修复”，更不能把某条变短输出自动当作质量改善。

所有逐调用差异保存在原始报告；`compare_reports()` 先检查清单、参考报告、模型/处理器/解码、线程、CPU 和调用键是否一致，再配对输出；缺失调用或配置不一致时拒绝比较。没有报告总体事实准确率、CIDEr 或人工一致率。

## 保存运行身份，并保留未压缩回退配置

FP32 为 `outputs/workstation_fp32_compare01/workstation_benchmark.json`，INT8 为 `outputs/workstation_int8_compare01/workstation_benchmark.json`。两组运行前负载均值分别约 1.18/0.60/0.37 与 3.01/1.36/0.67；未隔离后台负载，且只有一组顺序对照，不把差异外推为通用硬件结论。

| 记录 | SHA-256 |
|---|---|
| 新测 FP32 报告 | `e1fe69b04a4cf00109cb61e2e3f067a1d0660fe7c65b296bce02b007a2fb92ed` |
| INT8 报告 | `bbaaf4d4dfe5ae78fb616075971a038c37aa99223eddc96cf105ef1446b59bb4` |
| INT8 目录下 comparison.json | `1cf073082d75365fecc7d35ef1bddd8bb3e0671f74be5cffaaba86124feda1ef` |

结论：本次动态 INT8 降低调用延迟，但没有降低进程 RSS，且改变了大量描述。保留 float32 为回退，INT8 仍是待质量核验的候选配置。映射级内存诊断已补充，下一步优先完成独立人工事实复核，再决定是否扩大设备、后端或精度范围；不为追求漂亮数字更改本批测试集或只保留较好的输出。
