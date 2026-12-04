# BLIP 动态 INT8：权重减少后，哪些内存仍然驻留

[上一轮对照](WORKSTATION_INT8.md)发现动态 INT8 更快，却有更高 RSS。本轮读取 Linux 内存映射：普通参数的存储容量确实下降了，但原浮点文件映射仍驻留，匿名映射占用也增加了。这是本机加载与转换路径的诊断，不是量化普遍增加内存的结论。

## 分阶段读取映射，不改动计时基线

沿用相同工作站、BLIP 版本、10 图的原图与低细节视图、CPU 两线程和解码设置。FP32、INT8 分别启动独立进程，顺序执行；各预热两次，再运行全部 20 个输入一遍。没有并行运行测试或构建，没有清缓存、强制垃圾回收或调用分配器 trim，也没有展开量化权重来测量。本轮用于内存定位，延迟仍引用上一轮三次重复的报告。

[`memory_diagnostics.py`](memory_diagnostics.py)在导入、浮点加载、INT8 转换、预热、完整输入遍历后读取 `/proc/self/smaps`，按实际解析的缓存文件路径分组。快照指向没有扩展名的缓存 blob，不能仅凭 `.safetensors` 后缀识别映射。

Linux 的 `Rss` 是映射的驻留页，`Size` 是虚拟地址范围；`Anonymous` 单独记录该映射中的匿名页。文件映射也可能包含写时复制产生的匿名页，不能仅由路径推断页面性质。字段定义见 [Linux proc 文档](https://docs.kernel.org/filesystems/proc.html)。Safetensors 的 CPU 加载可以直接映射文件，见[官方加载说明](https://huggingface.co/docs/safetensors/en/speed)。本例另外检查普通参数存储指针是否位于模型文件映射内。

## 转换触及原权重页，同时增加匿名映射占用

下表单位为 MiB。映射 RSS 来自 `smaps`；进程当前 RSS 来自另一次读取的 `/proc/self/status`，采样时点与统计方式不同，不要求逐字节相加一致。“匿名映射”包括未命名区域、堆、栈等，不等于“量化权重”。

| 配置与阶段 | 原权重文件映射 RSS | 匿名映射 RSS | 进程当前 RSS |
|---|---:|---:|---:|
| FP32 浮点加载后 | 11.97 | 362.27 | 628.37 |
| FP32 预热后 | 853.75 | 423.49 | 1543.34 |
| FP32 完整遍历后 | 856.49 | 415.26 | 1537.26 |
| INT8 浮点加载后 | 12.19 | 361.67 | 629.13 |
| INT8 转换后 | 849.25 | 650.54 | 1758.84 |
| INT8 预热后 | 853.63 | 751.50 | 1875.77 |
| INT8 完整遍历后 | 856.13 | 753.67 | 1879.52 |

两组最终文件映射 RSS 几乎相同；匿名映射相差约 338.41 MiB，是本轮 RSS 差额的主要来源。INT8 转换阶段，文件映射 RSS 已从约 12 MiB 升至 849 MiB，匿名映射也从约 362 MiB 升至 651 MiB。原文件映射的 `Anonymous` 与 `Private_Dirty` 均为零，没有把整份浮点权重复制成私有脏页的证据。

该文件的虚拟映射范围约 943.88 MiB，不等于全部页面驻留。量化前，普通参数的去重存储容量为 943.81 MiB；转换后为 95.36 MiB。转换后仍有 133 个普通参数指向原文件映射，包括嵌入、卷积和归一化参数。文件映射仍存在，已经被访问的页没有因替换线性层就立即全部退出 RSS。

普通参数统计只检查存储指针与容量，不复制数据；动态量化模块的打包权重不属于普通参数，因此 95.36 MiB 不是量化模型总大小。本轮未把匿名区域继续分成打包权重、激活、工作区、已释放但由分配器保留的内存，不能给它们分别标注精确占比，也不能仅由当前驻留推断内存压力下的回收行为。

## 如何复现并核对运行身份

需先完成前序数据、模型缓存准备，并使用同一依赖环境；以下命令不下载模型。两种精度分别运行，输出目录必须不存在。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
python -m projects.image_text_retrieval.memory_diagnostics \
  --manifest projects/image_text_retrieval/outputs/coco_manifest.json \
  --images-dir data/external/coco/val2017 \
  --reference-report projects/image_text_retrieval/outputs/caption_run02/captions.json \
  --threads 2 --precision float32 \
  --output-dir projects/image_text_retrieval/outputs/memory_fp32_reproduce
```

第二次将精度换为 `dynamic-int8`，输出目录换为 `memory_int8_reproduce`。报告记录环境、模型配置、各阶段映射分类、普通参数存储容量和实际输出，不保存进程地址列表。本机实际使用前序实验的隔离 Python 环境与 Transformers 4.53.2、PyTorch 2.5.1+cu121，仍仅使用 CPU。

本轮 20 个输出与上一轮各自精度的文本及 token ID 全部一致。FP32 与生成参考 20/20 一致，INT8 为 3/20；这仍是输出一致性，不是事实准确率。

| 本地记录 | SHA-256 |
|---|---|
| `outputs/memory_fp32_01/memory_diagnostics.json` | `3d6cf62fe828ef70984f37d4e217ae24fa2def74d8f6bea6310cbe18aee13ece` |
| `outputs/memory_int8_01/memory_diagnostics.json` | `df341ce6f58211d02ef97e387e23840cdfa05ff3891bb85f52382479625a9100` |
| 两组使用的模型文件 | `90f4c493dfc6f4c2152c8bfcfd52ee141055feb835eea2dceb8b9231e5dbf17c` |

原始报告仍在 Git 忽略的输出目录中，需本地归档。本轮含诊断采样且只遍历一轮，其 RSS 数字不替换上一轮性能报告。当前仍保留 FP32 回退；独立人工质量复核未完成，不据此采用 INT8。若后续比较其他加载方式或后端，应另立配置，同时重新检查任务质量和运行资源。
