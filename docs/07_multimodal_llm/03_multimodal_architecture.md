# 7.3 多模态架构：编码器、接口与融合

**核心问题：** 图像编码成向量后，语言模型在哪里读取这些向量？接入前，哪些操作改变向量宽度，哪些改变位置数？

视觉编码器已经把图像变成一组向量，但语言模型还要知道每个向量有多少个数、总共要读几个向量。先用一个小数组分开这两件事，再比较两种接法：Qwen2.5-VL 把视觉向量放进语言模型的输入序列，BLIP 则让文本解码器通过交叉注意力读取独立的视觉序列。

---

## 案例：检查编码器与语言模型之间的序列接口

用 8 行、每行 4 个数模拟 8 个视觉位置。先逐行投影，再把相邻两行取平均。这里的平均只用来演示位置数怎样减少。

```python
import numpy as np

visual = np.arange(32, dtype=float).reshape(8, 4) / 32
projection = np.arange(24, dtype=float).reshape(4, 6) / 24
projected = visual @ projection
compressed = projected.reshape(4, 2, 6).mean(axis=1)
assert projected.shape == (8, 6)
assert compressed.shape == (4, 6)
assert np.allclose(compressed[0], (projected[0] + projected[1]) / 2)
print("输入、映射、压缩后的形状", visual.shape, projected.shape, compressed.shape)
```

输出依次是 `(8, 4) → (8, 6) → (4, 6)`。投影改变每行的宽度，平均改变行数。试着交换同一组里的两行：平均值不变，原来的顺序已无法从平均值恢复。

---

## 图像特征怎样进入语言模型的输入序列

看下图的两条生成路线：纯文本模型读取文本前缀；看图问答还要让语言模型读到图像信息。图文检索则输出相似度排名。

<div class="concept-diagram" tabindex="0" role="region" aria-label="文本预测、图文检索和视觉条件生成对照，可横向滚动">

![文本预测、图文检索与视觉条件生成的输入和输出对照](../public/diagrams/ch07-text-to-multimodal.svg)

</div>

[打开对照图原图](../public/diagrams/ch07-text-to-multimodal.svg)

<span id="输入网格与模型内部序列长度怎样交接"></span>
<span id="投影与-token-压缩"></span>

## Qwen 怎样把 240 个视觉向量填进输入序列

<div class="concept-diagram" tabindex="0" role="region" aria-label="视觉位置数量与向量宽度的实际接口，可横向滚动">

![固定单图中视觉编码、空间合并、语言占位与条件生成的张量关系](../public/diagrams/ch07-visual-language-interface.svg)

</div>

[打开 SVG 原图](../public/diagrams/ch07-visual-language-interface.svg)

[Qwen2.5-VL 单图实测](../../projects/image_text_retrieval/GENERATION_INTERFACE.md#真实前向-240个视觉向量确实进入语言模型)中，合并模块的输入是 `960 × 1280`，输出是 `240 × 2048`。每组 2×2 视觉位置合成一个位置；同时，每个向量变成语言模型要求的 2048 维。前面的 NumPy 算例把两步分开，这个模型在同一模块里完成两种变化。

语言模型首次读取的序列长为 273：240 个图像位置，另有 33 个位置承载提示和模板标记。实测中，从这 240 个位置取出的向量，与视觉模块的输出逐元素一致。向量宽度对得上只说明接口接通；能否读出小字、认出局部细节，要看任务结果。[7.4](04_high_resolution.md)再从原图的尺寸和切块出发，检查进入编码器的位置数。

## 文本解码器怎样读取独立视觉序列

另一种生成接口不直接拼接视觉与文本 token。本文的 [BLIP 图像描述实验](../../projects/image_text_retrieval/CAPTION_GENERATION.md)先产生视觉编码序列，再把它作为文本解码器交叉注意力的来源；解码器根据已生成文本逐步预测后继 token。可把文字位置理解为 Query、视觉序列提供相应 Key/Value，具体映射由模型学习。

这与 [4.4 的编码器—解码器](../04_transformer/04_architecture.md)呼应：编码器保留观测表示，解码器在条件信息上生成序列。BLIP 是固定的描述生成基线，不是本教程已训练的通用多模态大模型；模型接口见[固定版本官方说明](https://huggingface.co/docs/transformers/v4.53.2/en/model_doc/blip)。

## 在输入、编码后或中间层交换跨模态信息

![多模态融合策略](../../assets/ch07_fusion_strategies.png)

*图：按两种模态第一次共同参与计算的位置区分融合：输入、编码后的表示，或任务分数。*

Qwen 把图像和文字表示放入同一序列，再由语言模型在不同位置间传递信息；BLIP 在文本解码器的交叉注意力层读取视觉序列。两种方式都在得到答案前结合了两种模态。只改变视觉向量宽度的投影层仍只有图像输入；晚期融合则要等各模态先对同一任务打分，再合并这些分数。

<a id="sensor-fusion-and-attention" name="sensor-fusion-and-attention"></a>

### 两个温度传感器怎样按误差方差融合

两个传感器测同一个温度：读数分别是 20 ℃ 和 24 ℃。假设误差无偏、独立，已知误差方差分别是 1 和 9 ℃²。按逆方差分配权重后，两路的权重为 0.9 和 0.1，估计是 20.4 ℃，模型方差为 0.9 ℃²。第二路缺失时，只使用第一路，估计回到 20 ℃，方差为 1 ℃²。公式与条件见[附录 A.9](../appendix/A_math_reference.md#sensor-fusion-reference)。

在图文问答里，图和问题不是对同一个物理量的两次测量。交叉注意力按 Query 和 Key 的匹配程度决定从各视觉位置取多少信息；传感器算例则按已知测量误差分权。能迁移的是先问「每个来源提供什么、一路缺失后还剩什么」，而不是直接搬用加权公式。

<details>
<summary>运行双传感器算例</summary>

```python
import numpy as np

def fuse_temperature(readings, variances):
    readings = np.asarray(readings, dtype=float)
    variances = np.asarray(variances, dtype=float)
    if (readings.ndim != 1 or readings.shape != variances.shape
            or np.isinf(readings).any() or not np.isfinite(variances).all()
            or (variances <= 0).any()):
        raise ValueError("use same-length readings and positive finite variances")
    available = ~np.isnan(readings)
    if not available.any():
        raise ValueError("no measurement available")
    precision = 1 / variances[available]
    weights = precision / precision.sum()
    return weights @ readings[available], 1 / precision.sum(), weights

fused_temperature = fuse_temperature([20., 24.], [1., 9.])
missing_temperature = fuse_temperature([20., np.nan], [1., 9.])
print("estimate / model variance / available weights:", fused_temperature)
print("second sensor missing:", missing_temperature)
```

</details>

<span id="本节小结"></span>

<span id="多图与视频"></span>

多图任务还要分清答案来自哪一张图；视频任务要保留帧顺序。

---

**下一节：** [7.4 高分辨率图像处理](04_high_resolution.md)
