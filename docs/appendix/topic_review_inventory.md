# 专题审核清单

本页供维护者安排逐篇复核，不作为学习顺序。学习入口仍在各章首页；正文负责最低实践需要的概念，专题围绕一个推导、参数选择、实验或诊断问题增加内容。

## 状态怎样判定

- **专项已复核**：有明确范围的内容检查与对应测试；通过的是表中范围，不代表整篇所有命题、模型和设备都已实测。
- **局部已检查**：已有公式、术语或项目测试，但缺少整篇与正文的段落对照，需要继续复核。
- **待逐段复核**：尚无足够的逐篇审核记录；本轮只登记文件和待核对问题，不据此判定质量不合格。
- **兼容导读**：保留旧地址，负责转向主要讲解位置，不扩写第二份正文。

证据列中的测试名位于仓库 `tests/`，历史实施范围见[教程建设记录](E_construction_history.md)，编辑规范见[附录 E](E_project_maintenance.md)。更新状态时同时更新范围和证据；文件增加、改名或删除时同步本表。

项目测试不替代本文审核：每篇仍需核对问题定义、公式条件、正文分工与实验结论，不能仅凭关联代码通过就更新状态。

## 第 1—3 章：信号、优化与表示学习

<div class="topic-review-table" tabindex="0" role="region" aria-label="第1至3章专题审核清单，可横向滚动">

| 专题 | 状态 | 已有检查范围与证据 | 下一步 |
|---|---|---|---|
| [窗与滤波参数](../01_dsp/extensions/advanced_topics.md) | 专项已复核 | 泄漏、归一化、边缘；`test_window_topic.py` | 保留参数对照，STFT 与滤波定义引用正文 |
| [多速率采样](../01_dsp/extensions/multirate_sampling.md) | 专项已复核 | 指定频率幅度、混叠与时长；`test_dsp_topic_sequences.py` | 保留边界与同步区别；未验证全阻带、流式延迟或真实编码器收益 |
| [估计下界](../01_dsp/extensions/estimation_bounds.md) | 专项已复核 | 无偏方差、有偏 MSE 与不可辨识；`test_final_topic_review.py` | 保留正则、联合未知量与固定先验条件，不将下界当作已达到精度 |
| [子空间频率估计](../01_dsp/extensions/subspace_frequency_estimation.md) | 专项已复核 | 实／复信号维数、局部峰与模型输入；`test_final_topic_review.py` | 固定模型的算例通过；有色噪声、未知阶数、ESPRIT 与通用精度优势未验证 |
| [线性系统](../01_dsp/extensions/linear_systems.md) | 专项已复核 | 冲激／非零初始状态时序与直接反馈；`test_dsp_topic_sequences.py` | 保留递推与稳定条件，不将秩条件直接用于 RNN 或工具系统 |
| [随机过程](../01_dsp/extensions/stochastic_processes.md) | 专项已复核 | 平稳初始化、第0步观测与固定数据校正；`test_dsp_topic_sequences.py` | 图与机制已验证；真实设备噪声、平均收益与状态学习另验收 |
| [二阶方法与调度](../02_optimization/extensions/advanced_optimization.md) | 专项已复核 | 梯度、预算与职责；`test_content_ownership.py` | 保留梯度问题，并行与恢复状态引用第 5 章 |
| [凸分析](../02_optimization/extensions/convex_analysis.md) | 专项已复核 | 条件数／步长分离、对偶与联合非凸；`test_final_topic_review.py` | 构造目标通过；真实网络训练与泛化仍需任务实验 |
| [运筹建模](../02_optimization/extensions/operations_research_basics.md) | 专项已复核 | 分配、队列与序贯条件；`test_operations_research_documents.py` | 保留建模，服务负载验证引用第 8 章 |
| [树结构](../02_optimization/extensions/tree_data_structures.md) | 专项已复核 | 节点、路径与递归；`test_tree_documentation.py` | 分裂目标引用 2.7，不恢复不完整训练伪代码 |
| [表示能力与泛化条件](../03_deep_learning_fast/extensions/deep_learning_theory.md) | 专项已复核 | 存在性与误差分解；`test_topic_review_contracts.py` | 保留条件推导，通用训练清单引用正文 |
| [视觉几何与三维](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md) | 专项已复核 | 坐标约定、视差误差与尺度自由度；`test_final_topic_review.py` | 项目与文档算例已核对；真实场景重建、单目模型和 SAM 集成未实测 |

</div>

## 第 4—5 章：注意力、预测与训练反馈

<div class="topic-review-table" tabindex="0" role="region" aria-label="第4至5章专题审核清单，可横向滚动">

| 专题 | 状态 | 已有检查范围与证据 | 下一步 |
|---|---|---|---|
| [向量空间](../04_transformer/extensions/vector_space_basics.md) | 专项已复核 | Query 与 Value 对照；`test_attention_topic_examples.py` | 基础定义引用附录，保留数值算例 |
| [图与消息路径](../04_transformer/extensions/graph_theory_basics.md) | 专项已复核 | 消息方向、删边与传播；`test_attention_topic_examples.py` | 保留可达性，不重复 Q/K/V 推导 |
| [注意力变体](../04_transformer/extensions/attention_variants.md) | 专项已复核 | 完整／因果／局部连接；`test_remaining_topic_examples.py` | 加速内核未测，结构对照与执行测量分开 |
| [训练过程](../05_llm_basics/extensions/llm_training_details.md) | 专项已复核 | 文档边界、标签与阈值；`test_remaining_topic_examples.py` | 恢复与分布式执行尚无实测，不因打包算例通过而标为完成 |
| [后训练目标](../05_llm_basics/extensions/alignment_details.md) | 专项已复核 | 奖励、优势、裁剪与 KL；`test_reward_feedback.py` | 真实 GRPO 采样与参数训练另行建设 |
| [交互轨迹训练](../05_llm_basics/extensions/agentic_rl.md) | 专项已复核 | 观察、行动与 loss mask；`test_reward_feedback.py` | 规则执行不作为已训练策略 |
| [概率与编码](../05_llm_basics/extensions/information_theory_basics.md) | 专项已复核 | 编码、配对与打乱；`test_information_topic.py` | 保留压缩与任务证据的联系，不增加应用名录 |
| [微调方法](../05_llm_basics/extensions/finetuning_survey.md) | 专项已复核 | 更新空间与工程分工；`test_finetuning_documentation.py` | 保存与重载引用真实 LoRA 项目 |
| [评价设计](../05_llm_basics/extensions/evaluation_survey.md) | 专项已复核 | 样本划分、评分与分母；`test_content_ownership.py` | 新成绩链接逐条记录，人工判断单独登记 |
| [生成与缓存复用](../05_llm_basics/extensions/inference_optimization.md) | 专项已复核 | 单层缓存对照、历史／位置／权重失配；`test_inference_search_deployment_topics.py` | 保留复用前提；真实模型 logits 一致性与加速仍须实测 |

</div>

## 第 6—8 章：任务、模态对应与工程测量

<div class="topic-review-table" tabindex="0" role="region" aria-label="第6至8章专题审核清单，可横向滚动">

| 专题 | 状态 | 已有检查范围与证据 | 下一步 |
|---|---|---|---|
| [微调数据与重载](../06_llm_applications/extensions/finetuning_advanced.md) | 专项已复核 | 消息转换与 LoRA 入口；`test_finetuning_documentation.py` | 更新／重载已完成，任务收益未通过，分别记录 |
| [提示搜索](../06_llm_applications/extensions/prompt_search.md) | 专项已复核 | 频数投票、解析失败、并列与预算；`test_inference_search_deployment_topics.py` | 合成候选不是模型成绩；真实采样、验证器与树搜索另验收 |
| [工具执行检查](../06_llm_applications/extensions/agent_advanced.md) | 专项已复核 | 参数、权限与预算；`test_agent_documentation.py` | 规则执行器已测，真实模型选工具未接入 |
| [检索诊断](../06_llm_applications/extensions/rag_advanced.md) | 专项已复核 | RRF、证据与数据划分；`test_topic_review_contracts.py` | 完整检索到生成未测，不靠方法名替代实验 |
| [部署旧入口](../06_llm_applications/extensions/inference_deployment.md) | 兼容导读 | 主要内容转向第 8 章 | 检查跳转与准备材料，不扩写部署正文 |
| [配对与对齐训练](../07_multimodal_llm/extensions/multimodal_training_details.md) | 专项已复核 | 多正样本、冻结与梯度；`test_alignment_training.py` | 真实训练已完成但测试无收益，保留独立划分 |
| [多模态组件交接](../07_multimodal_llm/extensions/multimodal_applications_advanced.md) | 专项已复核 | 坐标、区域与来源；`test_multimodal_system_topic.py` | 组件算例不等于完整部署，真实集成另验收 |
| [硬件转换](../08_llm_engineering/extensions/hardware_acceleration_and_conversion.md) | 专项已复核 | 形状、回退与校准分工；`test_topic_review_contracts.py` | 尚无真实转换产物与目标设备成绩 |
| [服务负载策略](../08_llm_engineering/extensions/operations_research_serving.md) | 专项已复核 | 到达、拒绝与容量假设；`test_topic_review_contracts.py` | 工作站串行基线不当作并发压测 |
| [部署实验](../08_llm_engineering/extensions/inference_deployment.md) | 专项已复核 | 文本报告复算、量化证据与采用边界；`test_inference_search_deployment_topics.py` | 并发压测、量化独立质量复核与目标设备仍未完成 |

</div>

## 待复核顺序与独立验收

本轮清单中的内容复核已收尾：31 篇完成各自标注范围的专项检查，1 篇作为兼容导读；这不是全部命题、真实模型或设备均已验证。后续发现具体错误再定位修订，不继续以“剩余专题”泛化扩写。已有图文项目后续完成[CLIP真实输入预算](../../projects/image_text_retrieval/INPUT_BUDGET.md)，联合记录位置、检索、视觉前向与进程RSS，不把它记作语言接口压缩或端侧成绩。

页面展示另查近期改动的公式、代码块、图片和窄屏滚动。图像生成的独立人工判断仍按[复核说明](../../projects/image_text_retrieval/CAPTION_REVIEW.md)办理；本清单和页面截图不能代替事实复核。CLIP 编码预算与 [Qwen 三档语言接口预算](../../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md)已实测；后者已核对实际视觉位置、生成输出与工作站资源，任务质量门槛和采用判断尚未完成。真实 GRPO／Agentic RL 参数训练与目标设备验收仍为增量，不计入专题审核完成数量。
