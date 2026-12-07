# 从信号处理到大模型与多模态

<span id="全书概览"></span>
<span id="为什么从-llm-重新理解信息处理"></span>
<span id="llm-为什么能复用到多种任务"></span>

## 同一个模型为什么能做多种任务

给同一个语言模型一条记录：「14:20 泵停机，14:40 恢复」。请它概括，输出要交代发生了什么；改问「停机多久」，答案应是 20 分钟。两次都在逐步预测下一个词元；变的是模型看到的指令，模型参数保持不变。

<a id="方法发生了什么变化" name="方法发生了什么变化"></a>

信号处理中，有的变换由人设计，有的参数从观测中估计。深度学习也能让模型从数据中学出用于预测的特征。大规模预训练让同一个模型能根据不同上下文生成文字，指令微调帮助它按要求回答。是否答对，仍要按任务检查：摘要看关键事实是否保留，问答要核对停机时长。

比较两章里的方法时，从三个问题入手：输入保留了什么信息？哪些参数从数据中得到？结果用什么检查？

<a id="章节主线" name="章节主线"></a>
<a id="两种进入方式" name="两种进入方式"></a>

想选阅读顺序，见[学习路径与练习](02_learning_plan.md#按目标选择)。

<span id="与前置算法的连接"></span>
<span id="带着哪些问题学习"></span>

## 四条跨章节连接

<div class="concept-diagram" tabindex="0" role="region" aria-label="跨章节概念对应图，可横向滚动">

![从信号处理基础到语言模型和多模态的概念对应](../public/diagrams/tutorial-concept-connections.svg)

</div>

*图 0.1-1：按表示、聚合、参数学习和结果评价逐行阅读。虚线标出可对照的问题，框内章号可用来回查正文。*

窄屏可横向滚动，或[打开 SVG 原图](../public/diagrams/tutorial-concept-connections.svg)放大查看。

<a id="变换、参数估计与表示学习怎样衔接" name="变换、参数估计与表示学习怎样衔接"></a>

### 1. 变换、参数估计与表示学习怎样衔接

傅里叶变换使用预先定义的基函数；最小二乘、PCA 和自适应滤波也会利用数据估计参数或子空间。第 1 章已经包含数据估计，第 2 章把模型、目标、更新与独立评价组织成训练流程，第 3—5 章进一步联合学习中间表示与预测器。比较时应指出哪些部分固定、哪些参数从数据得到，以及它们服务什么目标。

<span id="lms、sgd-与-adam"></span>
<span id="lmssgd-与-adam"></span>

[LMS 的残差与单步更新](../02_optimization/02_adaptive_optimizers.md#lms-update)展示了自适应滤波怎样更新参数，同节的动量与 Adam 则用梯度的历史信息调整更新。[MAP 与 L2 算例](../02_optimization/05_linear_logistic_regression.md#map-regularization)说明先验何时能写成目标中的正则项。

<span id="卷积与注意力"></span>
<a id="局部聚合到内容相关聚合" name="局部聚合到内容相关聚合"></a>

### 2. 局部聚合到内容相关聚合

卷积按固定邻域聚合，RNN 按时间顺序传递状态，自注意力按内容相关性聚合 Mask 允许读取的位置。第 1—4 章用同一组输入输出问题比较这些机制。

[相关检测与 Q/K 算例](../04_transformer/01_attention.md#correlation-and-qk)从共同的内积出发，比较阈值判决和 Value 聚合，检查匹配分数与取回内容的区别。

<a id="频率表示与位置编码" name="频率表示与位置编码"></a>

同样用到不同频率的正弦和余弦，傅里叶变换用它们分析信号，[正弦位置编码](../04_transformer/03_positional_encoding.md#正弦位置编码)用它们表示序列中的位置。

### 3. 分类预测到序列生成

逻辑回归和带 softmax 输出的神经网络分类器估计类别条件概率；语言模型估计给定前缀的下一 token 条件分布。LLM 的生成过程反复选取下一个 token，并把已生成结果继续作为输入。SVM 等模型输出的决策分数需要额外校准，才能作为概率估计。

[概率评分算例](../05_llm_basics/06_evaluation.md#probability-calibration)固定二分类标签预测，比较缩放分数后的 Brier 与负对数似然；预测正确数与概率可靠性分别检查。

<a id="_4-模型能力到系统能力" name="_4-模型能力到系统能力"></a>
<a id="模型怎样进入工程系统" name="模型怎样进入工程系统"></a>
<span id="为什么现在适合系统学习"></span>

### 4. 模型答不上时，先查缺什么

假设助手要判断一条设备日志是否需要报警。规则已经给出但指令含糊，先改提示；规则清楚却反复判错，再用标注数据比较微调前后。若缺的是手册里的条文，先用 RAG 检索。若还要根据查询返回结果决定下一步查什么，再考虑让模型参与工具选择和流程决策（Agent）。第 6 章比较这些做法，第 7 章把问题扩展到图像、音频和文字，第 8 章再测量质量、延迟和资源开销。

检测中的阈值选择也会进入系统判断：[检索拒绝算例](../07_multimodal_llm/01_vision_language.md#retrieval-rejection)比较有匹配与无匹配查询，检查“找到了第一名”与“应该接受匹配”的区别。

## 多模态重点怎样延续传统工程思想

三类任务都在建立对应关系，检查依据却不同：时间同步量时刻差，空间配准量位置差，信号与文字的语义对齐则用已知配对检查检索排名。[7.2 的时间、空间与语义对应图](../07_multimodal_llm/02_signal_language_alignment.md#时间同步、空间配准与语义对齐分别对应什么)展开这三种检查。

信息组合继续看 [7.3 的双传感器融合](../07_multimodal_llm/03_multimodal_architecture.md#sensor-fusion-and-attention)：从同单位测量的可靠性与缺失处理出发，再比较多模态的注意力融合。输入网格的变化见 [7.4 的空间采样](../07_multimodal_llm/04_high_resolution.md#sampling-and-patches)，其中抽取、均值与 patch 重排各自保留的信息不同。

压缩也有不同对象：第1章用重构误差检查低维表示保留的结构；第5章用[概率与编码算例](../05_llm_basics/extensions/information_theory_basics.md)计算预测分布对应的码长；第7—8章改变输入或模型载荷，分别记录任务输出和资源开销。

[短事件的低秩反例](../01_dsp/08_matrix_decomposition.md#task-information-retention)展示了两种检查为何要同时做：总能量几乎保留，任务需要的短事件仍可能消失。

<span id="完成一章的判断标准"></span>
<a id="怎样用一个结果回看本章" name="怎样用一个结果回看本章"></a>

想用实验检查自己理解了什么，见[怎么读正文和做练习](03_how_to_use_this_tutorial.md#按什么顺序阅读和实践)。

## 延伸阅读

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (2019)
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022)
