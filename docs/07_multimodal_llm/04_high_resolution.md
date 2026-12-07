# 7.4 高分辨率图像处理

**核心问题：** 图像缩小后，小字还看得清吗？语言模型实际少读了几个视觉位置？

想象把一张含小字的图片缩小，再放回原尺寸。用同一套网格切图，切出来的图块数可以相同，但缩小时丢掉的笔画不会回来。所以先看图里还看得见什么，再数视觉编码器处理了多少位置。沿用 [7.3 的模型接口](03_multimodal_architecture.md)：如果模型还会把相邻位置合并，语言模型最终读到的是**合并后的**位置数。

[CLIP 的检索对照](#clip-input-budget)固定编码网格，实际编码位置都是 50，比较的是图像细节变化后，文→图首位命中率是否下降。[Qwen 的生成对照](#generation-budget-case)改变处理器预算，数的是同一组图最终送入语言模型的视觉位置：预算从 256 调到 64，实际位置从 228–247 个减到 54–56 个。前者数编码器的位置，后者数语言模型输入里的视觉位置，都不是输出词元数。

---

## 分辨率为什么影响成本

先检查模型真正接收的尺寸：文件分辨率提高，但处理器仍裁成固定大小时，编码位置数可能不变。若实际进入编码器的高宽同时放大 $k$ 倍、patch规则不变，像素与 patch 数才近似增加 $k^2$ 倍。

语言模型的上下文与 KV cache 还取决于后续投影、空间合并和接口规则；CLIP 检索只输出每图一个向量，不占用语言模型的视觉上下文。编码器位置数与语言接口 token 数分别记录。

分辨率不是越高越好：大面积背景可能只增加成本，缩放或分块也可能破坏全局布局。应根据最小目标尺寸和任务指标选择处理方式。

## 根据任务选择输入处理方式

先看任务依赖整图布局还是局部细节，再选下面一种处理方式。每种方式的最终位置数仍以处理器和模型的实际记录为准。

[固定与可变输入网格示意](../../assets/ch07_architecture_comparison.png)可以对照两种预处理怎样组织图像视图，以及图像向量在哪里和文本汇合。

### 方式一：保持宽高比缩放

将图像缩放到允许的像素或 token 区间，同时保持宽高比，并对边缘补齐。

优点是实现简单、只产生一个视图；缺点是长文档或全景图仍可能把文字缩得过小。

<a id="sampling-and-patches" name="sampling-and-patches"></a>

### 抽取像素、低通缩小与 patch 展平会丢掉什么

[第 1 章的抗混叠](../01_dsp/extensions/multirate_sampling.md)也适用于图像的空间采样。缩小图像改变像素网格；patch 化则先把局部像素组织成向量，后续投影与聚合是否丢失信息，还要检查具体计算。

用一张 32×32 的正负棋盘格比较三种操作：

```python
import numpy as np

sampling_image = (-1.0) ** np.indices((32, 32)).sum(axis=0)
point_sampled = sampling_image[::2, ::2]
patch_blocks = sampling_image.reshape(16, 2, 16, 2).transpose(0, 2, 1, 3)
block_average = patch_blocks.mean(axis=(2, 3))
flattened_patches = patch_blocks.reshape(256, 4)
restored_image = flattened_patches.reshape(16, 16, 2, 2).transpose(0, 2, 1, 3).reshape(32, 32)
print("original / point sample / block average means:",
      sampling_image.mean(), point_sampled.mean(), block_average.mean())
print("patch count x values per patch:", flattened_patches.shape)
print("flattening is reversible:", np.array_equal(restored_image, sampling_image))
```

逐隔一点抽取得到全 1 图像，原来的高频交替被混叠成常量。2×2 均值后得到全 0：它抑制了这个棋盘格频率，也丢掉了细节。均值核只用于本例对照，实际缩放需按目标带宽与插值方法检查频率响应。

patch 展平则得到 256 个四维向量，仍保存原来的 1024 个数值，可完整拼回原图。位置数减少不等于保留数值的总量已经减少；后续降维投影、均值聚合或裁掉边缘才可能进一步丢失信息。实际 ViT 的投影维度和秩、模型处理器的缩放规则应分别记录。本例没有运行编码器，不据此推断识别质量或计算加速。

一般线性投影要恢复任意 patch，需满足满列秩，而不只是输出维度足够；公式及数值稳定性条件见[附录 A.9](../appendix/A_math_reference.md#patch-invertibility-reference)。

### 方式二：分块

把图像切为多个局部块，必要时增加重叠，并保留一张低分辨率全局图：

```text
原图
  ├─ 全局缩略图：保留页面与物体关系
  └─ 局部块：保留文字、小目标和边缘细节
```

重叠区域能降低目标被边界截断的风险，但会产生重复 token。拼接视觉 token 时还要保留块的位置和顺序。

![图像分块示意](../../assets/ch07_image_tiling.png)

*图 7.4-1：左图按 512×512 像素块、256 像素步长划分 2048×2048 图像，每边 7 块，共 49 块；右图计算块数。观察相邻块的 50% 重叠区域。*

### 方式三：动态 token 预算

根据原图宽高比选择 patch 网格，并限制最小、最大视觉 token 数。它避免所有图像固定成同一正方形，但同一 batch 中序列长度不同，会增加 padding 和调度复杂度。

对高宽为 $H,W$、patch 边长为 $p$ 且边缘补齐的图像，网格估算为

$$N_{patch}=\left\lceil H/p\right\rceil\left\lceil W/p\right\rceil.$$

若具体模型再按 $m\times m$ 空间邻域合并，并对不整除边缘补齐，可估算语言接口的视觉 token 数为

$$N_{visual}=\left\lceil\frac{\lceil H/p\rceil}{m}\right\rceil\left\lceil\frac{\lceil W/p\rceil}{m}\right\rceil.$$

实际模型可能额外加入特殊 token、裁剪视图或采用其他压缩规则，应对照其处理配置记录数量。

![动态分辨率示意](../../assets/ch07_dynamic_resolution.png)

*图7.4-2：不同宽高比对应的patch网格；逐行比较图像形状和位置数量。*

### 方式四：多尺度或区域采样

多尺度输入同时处理全局和局部视图；区域采样先定位可能相关区域，再提高局部分辨率。它们可以减少无关背景，但依赖区域检测或任务先验，漏掉的区域无法在后续恢复。

## 选择与验证

| 场景 | 可先尝试 | 必查问题 |
|---|---|---|
| 普通照片问答 | 保持比例缩放 | 小目标是否仍可见 |
| 文档和图表 | 全局图 + 重叠分块 | 字符、坐标和跨块表格 |
| 多图输入 | 每图 token 上限 | 图像顺序和总上下文 |
| 低延迟系统 | 动态预算或区域采样 | 漏检与长尾延迟 |

比较方案时固定模型、数据和提示词，并记录：

- 原图与处理后尺寸；
- patch 网格、块数、重叠和视觉 token；
- 任务质量及按目标尺寸分组的错误；
- 预处理、模型推理和端到端延迟；
- 峰值显存与失败样本。

在同一配置下比较质量与延迟，再检查变化主要来自输入处理还是模型计算。

## 实验：比较缩放、分块与多尺度输入的 token 数

脚本根据图像尺寸、patch 大小和缩放规则计算网格与 token 数，并绘制处理方案；本实验记录的是输入几何与数量，任务质量和运行延迟需要接入模型后测量。

![高分辨率处理几何](../../assets/ch07_high_resolution_processing.png)

*图 7.4-3：原图、patch 网格、token 预算缩放和多尺度方案；柱状图按各网格计算 token 数。*

**代码文件：** [`code/ch07_multimodal_llm/high_resolution_processing.py`](../../code/ch07_multimodal_llm/high_resolution_processing.py)

```bash
python code/ch07_multimodal_llm/high_resolution_processing.py
```

分别改变原图尺寸、patch 大小或目标 token 数，记录网格、token 总数，以及缩放后文字或小目标的像素尺寸怎样变化。只比较目标预算时，可直接运行：

```python
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch07_multimodal_llm/high_resolution_processing.py")
image = demo.create_demo_image(1024, seed=42)
budget_results = {}
for budget in (144, 576):
    resized, resolution, grid = demo.dynamic_resolution_method(image, target_tokens=budget, patch_size=16)
    budget_results[budget] = {"resolution": resolution, "grid": grid}
    print("target:", budget, "resolution:", resolution, "grid:", grid, "positions:", grid[0] * grid[1])
```

方形输入的两组输出为 192×192/12×12 与 384×384/24×24；这里展示缩放网格，不运行识别模型。实际 Qwen 输入仍按后面的锁定处理器记录核对，不能用此算例替代。

需要单独比较空间合并比例时，可运行 [`qwen_vl_analysis.py`](../../code/ch07_multimodal_llm/qwen_vl_analysis.py)，改变 `patch_size`、`merge_size` 或图像形状。该脚本的数量来自假设配置，实际任务结果需要固定模型后测量。进入第 8 章时，带上这些输入配置、任务样本与质量下限。

![输入网格与合并配置对应的视觉 token 预算](../../assets/ch07_qwen_vl_analysis.png)

*图7.4-4：按固定patch与空间合并假设估算位置数量，比较输入尺寸、编码网格和合并后序列。数量与特征宽度的区别见 [7.3](03_multimodal_architecture.md#投影与-token-压缩)。*

---

<a id="clip-input-budget" name="clip-input-budget"></a>

## 实测：输入细节与实际编码位置分别改变什么

在现有图文项目中固定 CLIP 与50图／250描述，比较实际224、160、96输入，再加入“96放回224”。每次视觉前向都检查 embedding 层形状，实际位置数包含CLS，文本特征保持不变。

| 输入配置 | 实测位置数 | 图→文／文→图 R@1 |
|---|---:|---:|
| 原生224 | 50 | 0.980／0.916 |
| 实际160 | 26 | 0.960／0.912 |
| 实际96 | 10 | 0.840／0.820 |
| 96放回224 | 50 | 0.980／0.872 |

![同一 CLIP 图库上的编码位置、检索与 CPU 资源](../../assets/ch07_clip_input_budget.png)

*图7.4-5：四组各150次预热后视觉前向，独立图片仍为50张；中间不含预处理，右侧是整个进程RSS。查看[原图](../../assets/ch07_clip_input_budget.png)与[完整协议和记录](../../projects/image_text_retrieval/INPUT_BUDGET.md)。*

先比较位置数与两方向检索指标：把 96 的细节放回 224 网格，编码位置仍为 50，图→文首位命中不变，文→图已经退化；实际 96 网格减少位置，也进一步改变匹配结果。图中的耗时与 RSS 由 [8.6](../08_llm_engineering/06_edge_multimodal_deployment.md#clip-input-budget-resources)统一解释。

```bash
python -m projects.image_text_retrieval.input_budget
```

默认读取保存结果并复算时延摘要，不运行模型。低分辨率还使用位置编码插值，patch覆盖范围也改变，因此本例比较的是完整输入配置，不是仅删除 token。它延续重采样中“记录实际采样网格，再检查任务信息”的思路；更快、位置更少与语义对应更好分别由证据判断，不据该图库挑选通用最优预算。

<a id="generation-budget-case" name="generation-budget-case"></a>

## 生成案例：预算设置如何变成实际视觉位置

前面的 CLIP 实验看图文检索排名。这里改看图像描述：用同一个 Qwen2.5-VL-3B、同样的 10 张图、提示和贪心解码，只改变处理器的像素预算。先看第一行：预算设为 64，这组图在语言模型输入里实际占了 54—56 个视觉位置；输出仍最多生成 32 个 token。

| 名义预算 | 实际视觉占位范围 | 达32-token上限且无结束标记的图片 |
|---|---:|---:|
| 64 | 54—56 | 4/10 |
| 256 | 228—247 | 6/10 |
| 1024 | 1036—1080 | 6/10 |

为什么 64 不等于 64 个位置？预算先按 `预算*28*28` 换算成像素。处理器在保持宽高比的同时把尺寸取整到网格，所以实际位置数可能比预算少，也可能比预算多。实验逐图核对合并后的视觉向量数量和语言输入预留的位置数；计时前移除检查钩子，再预热并重复生成。

第三列数的是用完 32 个输出位置却还没生成结束标记的图片。要看同一张图的描述怎样变化，可到 [7.5 回放两档 Qwen 描述](05_applications.md#caption-replay)；全量原句见[三档结果](../../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md)。

无需下载权重即可复算已保存的计时与稳定性摘要：

```bash
python -m projects.image_text_retrieval.generation_budget
```

<span id="本节小结"></span>

进入 [8.6 的资源对照](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)时，沿用同一份 `generation_budget_results.json`，按相同预算关联实际占位与资源读数。字段读法见[项目记录](../../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md#按预算读取同一组记录)。

---

**下一节：** [7.5 多模态应用与指标](05_applications.md)
