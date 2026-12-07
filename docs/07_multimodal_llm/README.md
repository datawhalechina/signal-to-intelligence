# 第 7 章：多模态 LLM

给系统一张红色方块图，它可能找出「红色方块」的文字，也可能生成「红色方块在一张灰桌上」的描述。前者要给图和文字打匹配分；后者要让语言模型读取图像，还得核对描述里的细节能不能从图中看到。

音频遇到的是同一个问题：文字说「提示音在后半段」，表示里就得留住时间。第 1 章的时频分析在这里有了新的用途：不只看频率，还要为文字所指的事件保留线索。

![图文和音文检索按相似度排序；看图问答用图像特征和问题生成答案，再回到图里核对](../public/diagrams/ch07-multimodal-system-map.svg)

<a id="最低实践任务" name="最低实践任务"></a>

<a id="选一项实践-检索、匹配或描述回放" name="选一项实践-检索、匹配或描述回放"></a>
<a id="比较表示粒度与文本配对错误" name="比较表示粒度与文本配对错误"></a>
<a id="第二层-只改变一个表示参数" name="第二层-只改变一个表示参数"></a>
<a id="检索实践-先解释一个错例" name="检索实践-先解释一个错例"></a>
<a id="视觉条件生成-回放一张图的两条描述" name="视觉条件生成-回放一张图的两条描述"></a>
<a id="选做-比较两种图像块大小或音频窗长" name="选做-比较两种图像块大小或音频窗长"></a>

**动手入口：** 从一个结果开始：[找出图文错配](01_vision_language.md#项目实践-比较图文配对和表示遗漏的影响)、[找出音频时段错配](02_signal_language_alignment.md#最低实践任务)，或[对照同一张图的两条描述](05_applications.md#caption-replay)。

## 小节目录

| 小节 | 要回答的问题 |
|---|---|
| [7.1 视觉—语言对齐](01_vision_language.md) | ViT patch 与双编码器怎样形成可比较的图文表示？ |
| [7.2 非视觉信号—语言对齐](02_signal_language_alignment.md) | 波形、频谱与时频表示怎样匹配文本？ |
| [7.3 多模态架构](03_multimodal_architecture.md) | 视觉编码器、投影器与语言模型怎样连接？ |
| [7.4 高分辨率处理](04_high_resolution.md) | 缩放、分块怎样改变细节、视觉位置与输入预算？ |
| [7.5 多模态应用](05_applications.md) | 描述、问答和检索分别怎样定义输出与评价？ |
| [7.6 预测与错误对照](06_case_studies.md) | 怎样用已有结果区分表示遗漏、配对、训练与压缩错误？ |

<a id="代码实验" name="代码实验"></a>

[脚本与 Notebook](../appendix/C_code_guide.md#第7章-多模态llm)

<a id="专题阅读" name="专题阅读"></a>

## 按需选读

| 继续研究的问题 | 阅读入口 |
|---|---|
| 一图多描述怎样构造目标，哪些参数参与更新 | [配对数据与对齐训练](extensions/multimodal_training_details.md) |
| 图文匹配、区域定位和三维测量分别需要什么观测？ | [7.1 的视觉证据对照](01_vision_language.md#分别检查图文匹配、区域定位与空间测量) |
| OCR、检索与工具怎样传递区域、坐标与来源 | [多模态组件交接](extensions/multimodal_applications_advanced.md) |
| 固定模板在噪声和频率变化下怎样失败 | [音频鲁棒性对照](../../projects/audio_event_detection/README.md#固定模板在噪声与频率失配下会怎样) |
| 合成实验怎样进入真实录音验证 | [7.2 真实录音](02_signal_language_alignment.md#真实录音验证-类别原型能迁移到什么程度) |
| 压缩后哪些事件或匹配错误重新出现 | [8.6 时间分箱对照](../08_llm_engineering/06_edge_multimodal_deployment.md#音频实践-减少时间分箱会节省什么) |

<a id="进阶-用配对数据训练小投影器" name="进阶-用配对数据训练小投影器"></a>
<a id="可选训练-用配对数据训练小投影器" name="可选训练-用配对数据训练小投影器"></a>
<a id="independent-evaluation" name="independent-evaluation"></a>
<a id="选做-用独立数据评价候选配置" name="选做-用独立数据评价候选配置"></a>

做完示例后，可以继续看 [7.1 怎样训练一个小投影器](01_vision_language.md#用-64-个投影参数把配对监督变成匹配变化)，或按任务查 [7.6 的独立评价入口](06_case_studies.md#independent-evaluation)。
