<a id="_7-1-视觉—语言对齐-从图像-patch-到共享表示与语言接口" name="_7-1-视觉—语言对齐-从图像-patch-到共享表示与语言接口"></a>

# 7.1 视觉—语言对齐：从图像 patch 到共享表示

**核心问题：** 图像怎样形成表示，配对数据与对比目标怎样建立可用于检索的图文对应关系？

一张浅色背景上的红色方形，在[合成检索实验](#项目实践-比较图文配对和表示遗漏的影响)里被配成了「浅色背景上的红色圆形」。颜色和背景都匹配，错的是形状：省略这个属性后，两条描述在这组特征上就没有区别。

首读先用下面的规则检索找一条只差形状的错例。看懂错例后，再看 ViT 怎样组织图像，双编码器怎样从配对数据学习匹配。

<a id="项目实践-比较图文配对和表示遗漏的影响" name="项目实践-比较图文配对和表示遗漏的影响"></a>

## 合成检索：少了形状，哪张图会排错？

从仓库根目录运行，无需下载模型或数据：

```bash
python -m projects.image_text_retrieval.main
```

在 `projects/image_text_retrieval/outputs/metrics.json` 中比较 `coarse_without_shape` 和 `full_attributes`：

1. 各记录图→文和文→图的 Recall@1，即首位命中的比例。两组使用相同的图片和描述。
2. 在缺少形状的结果中找 `red-square-light`（浅色背景上的红色方形），核对首位描述为什么把它认成圆形。

两侧都用规则表示颜色、形状和背景。去掉形状以后，颜色和背景相同的候选就分不开了。**能用这一条错例解释排名变化，就完成首读。** 想了解图像怎样变成向量序列，继续看下面的 ViT；想改变配对、训练投影或运行真实编码器，见[后面的选做实验](#图文检索实践-先看排名-再选择是否训练)。

<span id="图像和文本为什么不能直接比较"></span>

## ViT 如何把图像变成 patch 序列

Vision Transformer（ViT）把图像划分为 patch，并将每个 patch 映射到 $d$ 维向量。设图像高宽为 $H,W$，patch 高宽为 $P_h,P_w$，则 patch 数近似为

$$
N=\left\lceil\frac{H}{P_h}\right\rceil
  \left\lceil\frac{W}{P_w}\right\rceil.
$$

这个计数假设边缘不足一块时先补边；若直接丢弃不完整 patch，应改用向下取整。本节脚本采用后一种方式，下面用可整除的图像尺寸比较 patch 大小，避免混入边界处理差异。

经过线性投影和位置表示后，视觉编码器接收

$$
\mathbf X_I\in\mathbb R^{N\times d},
$$

并输出视觉序列

$$
\mathbf H_I=f_I(\mathbf X_I)
\in\mathbb R^{N\times d_I}.
$$

![ViT patch 划分与位置表示](../../assets/ch07_vit_patches.png)

*图 7.1a：图像先划分为 patch，每个 patch 经线性投影并加入位置表示，再进入视觉编码器。patch 大小决定表示单元数量，也影响小目标、文字和局部边界能否保留。*

**代码文件：** [`code/ch07_multimodal_llm/vit_patches.py`](../../code/ch07_multimodal_llm/vit_patches.py)  
**运行方式：** `python code/ch07_multimodal_llm/vit_patches.py`

首次先从默认图中找到一个 patch 及其对应向量，记录位置数与向量维度。第二层再固定同一输入，只改变 patch 大小；下面的最低对照可在仓库根目录运行，不重新生成教程图片：

```python
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch07_multimodal_llm/vit_patches.py")
patch_results = {}
for size in (16, 32):
    result = demo.run_experiment(img_size=224, patch_size=size, d_model=32)
    patch_results[size] = result
    print("patch:", size, "count:", result["num_patches"],
          "flattened:", result["patches"].shape, "embedded:", result["embeddings"].shape)
```

两组分别得到 196 和 49 个 patch；嵌入维度都为 32，位置数量与向量维度分开记录。检索对照从[下面的合成检索实践](#图文检索实践-先看排名-再选择是否训练)进入。分块示例使用随机投影，检索项目使用属性编码器；保存各自结果，不把修改 patch 大小解释成该检索器的性能变化。

patch 不是越小越好。减小 patch 会保留更多空间细节，同时增加视觉 token 数。标准全注意力若序列长度为 $N$、特征维度为 $d$，注意力分数矩阵包含 $N^2$ 个元素，主要矩阵计算量近似为 $O(N^2d)$；若显式保存分数或概率矩阵，相应中间存储近似随 $N^2$ 增长。

例如 $2048\times2048$ 图像使用 $16\times16$ patch 时共有 $16384$ 个 patch，单头分数矩阵就包含约 $2.68\times10^8$ 个元素。实际模型通常还会使用缩放、分块、局部注意力、分层结构或 token 合并控制成本，第 7.3—7.4 节将继续讨论。

### CNN 与 ViT 如何形成不同的视觉表示

CNN 从局部连接和权重共享出发，通过多层卷积、下采样和特征融合扩大有效感受野；ViT 则把 patch 组织成序列，在全注意力设置下允许任意可见 patch 直接交换信息。

![CNN 与 ViT 的信息聚合范围](../../assets/ch07_vit_cnn_comparison.png)

*图 7.1c：沿 CNN 的层级查看局部感受野怎样扩大，再沿 ViT 的连接查看 patch 间的信息聚合路径。*

选择视觉编码器时应检查：

- 任务依赖局部纹理、全局关系还是多尺度目标；
- 预训练数据是否覆盖目标领域；
- 输出需要全局向量、patch 序列还是多尺度特征；
- 输入分辨率、延迟和内存预算是否允许相应 token 数。

## 双编码器如何学习图文检索空间

CLIP 类方法分别使用图像编码器 $f_I$ 和文本编码器 $f_T$。对一批配对样本 $(I_i,T_i)$，先得到归一化向量：

$$
\mathbf v_i=\frac{f_I(I_i)}{\lVert f_I(I_i)\rVert},
\qquad
\mathbf t_i=\frac{f_T(T_i)}{\lVert f_T(T_i)\rVert}.
$$

先考虑每张图像只有一条标注正描述、每条描述也只有一张标注正图，并按同一索引排列的 batch。此时图像到文本方向的批内对比损失可写为

$$
L_{I\to T}=-\frac1B\sum_{i=1}^{B}
\log
\frac{\exp(\mathbf v_i^{\mathsf T}\mathbf t_i/\tau)}
{\sum_{j=1}^{B}\exp(\mathbf v_i^{\mathsf T}\mathbf t_j/\tau)},
$$

文本到图像方向交换两种模态，常用的对称目标为

$$
L_{\mathrm{contrastive}}
=\frac12\left(L_{I\to T}+L_{T\to I}\right).
$$

图文配对本身就是监督信号，即使数据没有人工类别标签，也不能表述为“不需要对齐标签”。损失让正确配对相对同批其他组合获得更高相似度，但不保证每个未配对组合都在语义上无关；重复图像、近义描述和多义文本都可能形成假负例。

一图多描述时，需要显式正样本矩阵，而不是默认只有对角线为正。数据划分、等权多正样本目标和更新检查见[训练专题](extensions/multimodal_training_details.md#对比学习目标)。本节先用单正样本目标理解匹配机制。

| 组件 | 输入 | 输出 | 主要职责 |
|---|---|---|---|
| 视觉预处理 | 图像 | patch、区域或多尺度输入 | 决定空间细节怎样进入模型 |
| 视觉编码器 | 视觉表示单元 | patch 序列或汇总向量 | 提取图像中的任务相关结构 |
| 文本编码器 | 文本 token | token 序列或汇总向量 | 形成可比较的文本表示 |
| 投影器 / 池化 | 编码器输出 | 目标维度的向量或序列 | 调整维度、数量和接口形式 |
| 对齐目标 | 配对图文及其表示 | 训练损失 | 让匹配关系在表示空间中可区分 |
| 任务接口 | 已对齐或可交互的表示 | 排名、类别或文本 | 完成检索、零样本分类或生成 |

### 温度如何改变对比目标的分布

温度参数 $\tau>0$ 缩放相似度 logits：

$$
p_i(\tau)=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}.
$$

较小的 $\tau$ 使分布更集中，高分负例和错误配对对梯度的影响可能增大；较大的 $\tau$ 使分布更平缓，匹配与非匹配之间的训练信号可能变弱。最终效果还取决于 batch 构造、学习率、相似度分布以及温度是否参与学习。

![温度对 softmax 分布的影响](../../assets/ch07_temperature_effect.png)

*图 7.1d：固定同一组 logits，对照不同温度下各候选项的概率，观察分布由集中到平缓的变化。*

**代码文件：** [`code/ch07_multimodal_llm/architecture_diagrams.py`](../../code/ch07_multimodal_llm/architecture_diagrams.py)
**运行方式：** `python code/ch07_multimodal_llm/architecture_diagrams.py`

### 检索接口与语言生成接口解决不同问题

双编码器输出可比较向量，用于排序与零样本分类；生成接口保留视觉序列，并将其接入语言模型。本节用配对数据和对比目标检查对应关系，具体的投影维度、序列压缩与融合位置由 [7.3](03_multimodal_architecture.md)展开。

投影决定向量如何映射到目标空间；配对目标的梯度可以更新投影参数，改变图文匹配。先检查张量维度能否衔接，再用独立样本的排名评价学到的对应。生成任务另检查回答与输入图像的事实关系。

<details>
<summary>选读：用随机向量核对相似度矩阵怎样排序</summary>

下面的脚本用图像编号和文本字符串生成随机向量，演示余弦相似度与排序；它没有读取图像像素、调用 CLIP 或训练模型。因此，矩阵中的高分只来自模拟向量，语义匹配需要用后面的预训练模型或配对实验检查。

![模拟随机向量的余弦相似度矩阵](../../assets/ch07_clip_similarity.png)

*图 7.1b：行对应模拟图像向量，列对应模拟文本向量，颜色表示余弦相似度。逐行找到最高分列，观察候选文本的排序。*

**代码文件：** [`code/ch07_multimodal_llm/clip_similarity.py`](../../code/ch07_multimodal_llm/clip_similarity.py)
**运行方式：** `python code/ch07_multimodal_llm/clip_similarity.py`

</details>

<a id="分别检查图文匹配、区域定位与空间测量" name="分别检查图文匹配、区域定位与空间测量"></a>

## 按需查阅：用什么证据核对匹配、定位与空间测量

图文对比目标主要要求匹配图文的整体表示比不匹配组合更接近。即使检索结果正确，全局向量也可能忽略小目标、像素边界、遮挡顺序和度量深度。生成式系统保留视觉序列后能够处理更细粒度的问题，但能力仍取决于分辨率、位置表示、训练监督和推理接口。

因此，多模态评测需要区分三个层次：

- **语义层**：图像内容与文本描述是否匹配；
- **定位层**：类别、文字或关系能否落到正确区域；
- **空间层**：深度、位姿和跨视图关系是否满足几何或传感器证据。

按任务组合视觉编码器、检测、分割或几何模块时，需要分别检查观测和输出：

| 模块 | 所需观测 | 输出与评价 |
|---|---|---|
| 检测 | 图像 | 类别、框；按统一匹配规则计算 AP、召回率 |
| 分割 / SAM | 图像；提示驱动方法另需点、框或掩码 | 像素类别或区域；IoU、Dice、边界误差 |
| 深度与多视图几何 | 标定、多视图对应或深度观测；单目模型另用训练先验 | 深度误差、位姿误差、重投影误差 |
| 图文对齐 | 图像与候选文本 | 相似度与排名；双向 Recall@K、MRR |
| 问答与描述 | 图像与问题或指令 | 回答与描述；任务正确率、事实与图像证据的一致性 |

例如，对“杯子在桌子上”的回答，可以分别检查对象类别、杯子所在区域，以及接触或遮挡关系；若问题是“杯子离相机多远”，则进一步使用深度真值、标定或多视图观测评价。检测框、掩码和深度等中间结果应各自与标注或观测核对，再用于生成回答。第 3 章的[二维观测到三维空间](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md)介绍了这些空间量的计算条件与误差来源。

### 如何验证视觉—语言对齐是否有效

相似度范围受编码器、归一化、温度、候选集合和数据分布影响。检索时先比较正确文本在固定候选集中的排名；需要阈值判决时，在独立验证集上根据误报和漏报选择阈值。

本节用 Recall@K、MRR 和分组召回评价检索，分别检查两个查询方向、近义描述和困难负样本。按图像质量、目标尺度、语言或类别分组，观察哪些查询更容易排错。零样本分类需另外固定类别与文本模板；问答、描述和定位按 [7.5 的任务指标](05_applications.md#按描述、问答和排序输出选择评价指标)及 [7.1 的空间观测说明](#分别检查图文匹配、区域定位与空间测量)评价。

<a id="retrieval-rejection" name="retrieval-rejection"></a>

### 选做：候选库里没有正确项时，怎样拒绝匹配

[1.6 的检测阈值](../01_dsp/06_signal_detection.md)先定义正负类，再比较接受与拒绝。检索也需要这一步：每个查询都会有排名第一的候选，但正确项可能根本不在库中。

下面构造六个查询、三个候选的分数，只练习判决；分数不是 CLIP 实测值，也不是正确概率。前四个查询有正确项，后两个没有，使用 `-1` 标记：

```python
import numpy as np

rejection_scores = np.array([
    [.95, .30, .20], [.85, .40, .10],
    [.20, .80, .30], [.10, .65, .40],
    [.75, .50, .30], [.55, .40, .20],
])
relevant_candidate = np.array([0, 0, 1, 1, -1, -1])
top_candidate = rejection_scores.argmax(axis=1)
top_score = rejection_scores.max(axis=1)
known = relevant_candidate >= 0
rejection_results = {}
for threshold in (.5, .7, .9):
    accepted = top_score >= threshold
    correct = accepted & (top_candidate == relevant_candidate)
    result = {
        "accepted": int(accepted.sum()),
        "correct_accepts": int(correct.sum()),
        "known_match_recall": float(correct[known].mean()),
        "no_match_false_accept_rate": float(accepted[~known].mean()),
    }
    rejection_results[threshold] = result
    print(threshold, result)
```

三个阈值接受 6／4／1 个查询，无匹配查询的误接受率为 1／0.5／0；有匹配查询的正确接受比例为 1／0.75／0.25。后两项的分母分别是 2 个无匹配查询与 4 个有匹配查询。提高阈值减少误接受，也会拒绝原本可找对的结果；若首项排名本身错误，阈值也不能把它自动排对。

真实任务应在验证集中同时包含有匹配与无匹配查询，按错误代价选阈值，再冻结阈值评价测试集。报告正确接受、错误接受和拒绝；候选库或编码器变化后重新核对分数分布。该练习尚未为项目加入拒绝器，现有 Recall@K 仍按各自相关性矩阵计算。

若还要把分数解释为正确概率，需另做[概率校准检查](../05_llm_basics/06_evaluation.md#probability-calibration)。阈值可直接作用于非概率分数，校准则需要定义事件、标签和独立评价口径。

<a id="图文检索实践-先看排名-再选择是否训练" name="图文检索实践-先看排名-再选择是否训练"></a>

## 选做：改变配对、训练投影或检查真实编码器

<span id="三类实验分别能说明什么"></span>

按想验证的问题选一项。投影训练和公开数据检索是并列选项。

| 要回答的问题 | 实验入口 | 记录什么 |
|---|---|---|
| 配错文本后，排名怎样变？ | 复用[合成检索](#项目实践-比较图文配对和表示遗漏的影响)，比较 `full_attributes` 与 `full_with_pairing_errors` | 比较双向排名与一个错例。这里通过轮换文本向量模拟错配，不更新模型参数 |
| 配对损失怎样改变投影参数？ | [小投影训练](#用-64-个投影参数把配对监督变成匹配变化) | 参数更新、验证选步与测试排名 |
| 预训练编码器在真实图片上怎样排序？ | [COCO 固定参数检索](#公开数据实践-在-coco-描述上检查真实编码器) | 固定权重、预处理和相关性标注，记录双向指标 |

[图文检索项目说明](../../projects/image_text_retrieval/README.md)提供随机分数对照、一图多描述的标注和完整排名指标。

<a id="用-64-个投影参数把配对监督变成匹配变化" name="用-64-个投影参数把配对监督变成匹配变化"></a>

### 用 64 个投影参数把配对监督变成匹配变化

```bash
python -m projects.image_text_retrieval.alignment_training
```

该实验冻结规则提取的图像属性和词表解析的文本属性，对图像侧施加固定正交坐标变换，只训练 8×8 投影矩阵。把 $XW$ 归一化后，与文本向量计算两个方向的对比交叉熵；梯度经过归一化与投影回传到 $W$。这是实际参数训练，不更新原始编码器，也不训练 CLIP。

18 张图像按 12／3／3 分为训练、验证和测试，同一图像的两种描述始终同组。训练只用训练组的精确配对，每步用验证组损失选择检查点，测试组留到选定之后评价。词表别名和属性提取规则事先固定，因此本实验的未见样本是属性组合，不是未知词汇或真实视觉分布。

![投影对齐的训练损失、验证损失及测试查询的训练前后相似度](../../assets/ch07_alignment_training.png)

*图 7.1-2：左图为训练与验证对比损失，虚线标出选中步数；右侧两图使用同一颜色范围，显示三张测试图像对全部 18 条精确描述的相似度，方框标出正确项。完整评价另包含每图的同义描述，共 36 条。*

保存 `projects/image_text_retrieval/outputs/alignment_training/metrics.json` 中的一次参数更新与验证选步，再用 `scores.npz` 核对测试排名。参数和运行步骤见[项目入口](../../projects/image_text_retrieval/README.md#轻量对齐训练怎样改变匹配)，选定检查点的成绩与错误解释见 [7.6](06_case_studies.md#图文检索-从错误排名判断缺失了什么)。该任务学习有限属性组合的投影对应。

准备好真实特征后，也可做[冻结 CLIP 后的投影训练](../../projects/image_text_retrieval/REAL_ALIGNMENT.md)：独立的 60 图按 40／10／10 分组，保持编码器冻结，只更新从恒等映射开始的投影器。已有结果中，验证损失下降，但测试双向 Recall@1 未变、图→文 mAP 回退。与合成坐标恢复对照，说明预训练表示本来能匹配时，新增投影不一定改善排名。

<a id="公开数据实践-在-coco-描述上检查真实编码器" name="公开数据实践-在-coco-描述上检查真实编码器"></a>

### 公开数据检索：在 COCO 描述上检查真实编码器

[COCO + CLIP 实验](../../projects/image_text_retrieval/COCO_RETRIEVAL.md)筛选许可记录为 CC BY 或 CC BY-SA 的图片，保留一图多描述关系，并冻结图片、标注与模型版本。默认只建立评价图库，不把同一批图片同时用来训练或调参。重跑 COCO 对照需另行准备数据与权重；前面的合成检索可以离线完成。

沿同一条计算路径核对：

1. 图片经过模型默认预处理，视觉编码器输出全局向量；人工描述经过分词和文本编码器输出文本向量。
2. 两侧向量归一化，计算 $N_I\times N_T$ 相似度矩阵；50 张图至少有 250 条描述，不能按方阵对角线判断正确性。
3. 用显式相关性矩阵分别评价两个方向，查看首个相关项的排名与错误案例。

预训练模型已经通过配对目标学习过对应关系，这里是**固定参数推理**，不是重新训练 CLIP。两个方向的成绩、随机对照与错误查询见[实测报告](../../projects/image_text_retrieval/COCO_RESULTS.md)，评价范围是其中锁定的小型许可筛选图库。

<span id="结果判断-先定位错误-再选择改动"></span>
<span id="本节小结"></span>

排名出错时，可对照 [7.6 的图文错例](06_case_studies.md#图文检索-从错误排名判断缺失了什么)，区分表示遗漏、输入错配和训练导致的排序变化。生成接口见 [7.3](03_multimodal_architecture.md)；一图多描述的训练目标见[对齐训练选读](extensions/multimodal_training_details.md#对比学习目标)。

**下一节：** [7.2 从非视觉信号到语言对齐](02_signal_language_alignment.md)
