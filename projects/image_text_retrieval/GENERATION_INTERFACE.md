# 单图检查：视觉网格如何进入语言模型

## 先观察接口，再比较预算

CLIP 检索的每图512维向量不占用语言模型上下文。本实验另用 Qwen2.5-VL-3B，检查图片经过视觉编码和空间合并后怎样填入语言序列，不沿用CLIP位置数当作生成模型成绩。

固定官方模型 `Qwen/Qwen2.5-VL-3B-Instruct`，版本 `66285546d2b821cf421d4f5eb2576359d3770cd3`。必需文件包括两个safetensors分片、配置、处理器与分词器，总计7520892432字节（约7.00GiB），不下载其他权重格式。权重与生成记录放在Git忽略目录。

## 一张图要核对哪些实际张量

复用冻结COCO清单中的首图285，不输入参考描述。固定提示为“Describe the visible objects and their spatial relationships in one sentence.”，batch=1、BF16、SDPA、贪心生成、新增上限32token，使用缓存，不训练或量化。处理器使用slow路径，`min_pixels=max_pixels=256*28*28`。像素约束是配置，不承诺恰好产生256个视觉位置，实际网格仍须读取。

脚本在一次真实生成中检查：

1. `image_grid_thw` 与实际 `pixel_values` 行数一致。
2. merger输入与输出的实际形状符合空间合并规则。
3. 最终视觉输出行数与文本输入中的图像占位数量一致。
4. 语言模型首次prefill中，相应位置的向量与最终视觉输出逐元素完全相同。

同时保存生成文本与token ID、输入长度、处理网格、模型文件哈希、源图身份和执行代码哈希。输出事实状态保持 `not_reviewed`，不自动继承此前BLIP人工观察。

## 在缓存完整后显式运行

默认入口不联网、不加载模型：

```bash
python -m projects.image_text_retrieval.generation_interface
```

实际运行需CUDA支持BF16、兼容的PyTorch与Transformers、Pillow、本地完整权重和COCO图片。现存 `llm_vllm_cu128` 已通过模型类导入检查，版本为PyTorch2.8.0+cu128、Transformers4.57.1；此前的 `llm_algo_cnb_gpu` 环境已不存在，不将旧环境成绩混入本次记录。项目通用vision依赖的最低版本不保证包含本脚本接口，复现时应核对这里的明确版本。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/yulinlin/anaconda3/envs/llm_vllm_cu128/bin/python \
  -m projects.image_text_retrieval.generation_interface --run-model \
  --snapshot data/external/model-cache/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --output-dir projects/image_text_retrieval/outputs/generation_interface01
```

输出目录必须尚不存在。CUDA不可用时直接停止，不静默退回CPU或更改精度。GPU在受限执行环境中可能不可见，应分别核对主机和运行进程的CUDA访问，不从沙箱中的失败推断驱动损坏。

## 资源读数有什么范围

记录加载后的CPU RSS／VmHWM和PyTorch CUDA已分配、保留及峰值字节；调用前重置CUDA峰值计数。显存指标只覆盖本进程PyTorch分配器，不是整张显卡占用；VmHWM包含进程加载历史。检查钩子额外保存一份视觉输出副本，读数是带仪表的诊断状态，不当作无钩子的性能结果。

调用前后进行CUDA同步，记录单次生成调用耗时。本次没有预热、重复、分位数、首token回调或TTFT测量，不能写作延迟基准、逐token速度或端侧成绩。

2026-12-04 权重下载完成，处理器与单图真实前向分别验证通过。两阶段原始记录独立保留，下面先列处理器结果，再列真实模块输出。

## 实测处理器：名义256预算，实际240个占位

Python3.12.16、Transformers4.57.1，在CPU读取同一图片285（宽586、高640），使用上述处理器和固定提示，得到：

| 实际处理结果 | 数值 |
|---|---|
| `image_grid_thw` | `[1,32,30]` |
| 对应处理画布（高×宽） | 448×420 |
| `pixel_values` 形状 | `[960,1176]` |
| 空间合并配置 | 2×2 |
| 图像占位数 | 240 |
| 总输入token数 | 273（含视觉占位、提示和模板标记） |

网格乘积960与实际像素patch行数一致，按2×2合并计算为240，与实际图像占位数量一致。处理器保持纵横比并对齐网格，像素设置不保证精确命中名义预算；本图最终画布188160像素，不是配置值200704。1176是本实现展平的像素patch宽度，不是语言模型隐藏维数。

此处没有加载模型权重，没有执行merger、视觉编码或语言前向。240是实测分词占位数量，合并后的特征行数尚未被真实模块输出验证；输出质量、延迟、显存及TTFT均未测量。公开记录为 [generation_processor_results.json](generation_processor_results.json)，原始记录为 `outputs/generation_processor01/report.json`，含源图、处理器文件与执行代码哈希。

仅复现这一阶段可运行（其余快照与新输出目录参数同上）：

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/yulinlin/anaconda3/envs/llm_vllm_cu128/bin/python \
  -m projects.image_text_retrieval.generation_interface --processor-only \
  --snapshot data/external/model-cache/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --output-dir projects/image_text_retrieval/outputs/generation_processor_reproduce
```

## 真实前向：240个视觉向量确实进入语言模型

同一图片、提示和预算，在RTX5070Ti Laptop上完成一次CUDA BF16／SDPA生成。环境为Python3.12.16、PyTorch2.8.0+cu128、Transformers4.57.1，没有量化或CPU卸载。

| 检查点 | 实际形状或结果 |
|---|---|
| merger输入 | `[960,1280]` |
| merger输出 | `[240,2048]` |
| 视觉模块最终输出 | `[240,2048]` |
| 语言模型首次prefill输入 | `[1,273,2048]` |
| 从语言输入抽取的图像位置 | `[240,2048]` |
| 图像位置向量与视觉最终输出 | 逐元素完全相同 |

这里960到240是2×2空间合并带来的位置数变化，1280到2048是特征宽度变化；两者应分别观察。273是本次完整模板输入长度，不是273个图像位置。语言模型生成后续token时不再次把完整图像作为新文本输入。

实际输出原句如下，新增24个token（含结束标记），状态仍为 `not_reviewed`：

> The image features a brown bear with its head turned slightly to the left, set against a backdrop of green grass.

这条句子来自新模型；此前BLIP复核未评价这里的“头部向左”等陈述，不能直接判整句通过。运行提示默认 `temperature` 在贪心模式可能被忽略，未为消除提示而事后更改配置；完整默认配置随报告保存。

一次带hook、无预热的生成调用约1.533秒，只作诊断记录。加载后CUDA已分配约7.11GiB，调用阶段已分配峰值约7.16GiB、保留峰值约7.39GiB；测量后CPU RSS约1.99GiB，进程历史峰值约4.72GiB。CUDA峰值在调用前重置；CPU历史峰值没有重置。这些口径不同，不能相加成模型大小，也不是整卡显存或生产服务峰值。

公开完整记录为 [generation_interface_results.json](generation_interface_results.json)，原始报告为 `outputs/generation_interface01/report.json`，保存权重分片、配置、处理器、源图与执行代码哈希。输入网格、占位和实际模块形状已核对；这只关闭单图接口验证，不关闭三档预算、重复性能测量、独立事实复核或端侧验收。

## 下一步怎样扩展成预算实验

后续已按预先固定规则完成 [三档预算实测](GENERATION_BUDGET_RESULTS.md)：实际占位、重复耗时、输出长度和内存分别保存，人工事实评价仍待做。下面保留该扩展的设计要求。

单图通过后，再预先固定低、中、高三档预算，保持图片、提示、权重精度与解码一致；每档独立进程，预热后串行重复，保存实际视觉位置数、输入长度、输出长度与逐次耗时。另做匿名事实复核，不把变短、流畅或更快自动算作质量提升。若要选择采用配置，另外冻结开发／独立评价划分和门槛，不在原冻结图库上反复选优。
