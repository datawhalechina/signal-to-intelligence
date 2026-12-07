# 章节项目与综合项目

项目把数据、基线、指标和错例放在同一个任务里。章首页的动手入口也可以直接连到项目的基础流程；真实数据、训练和部署按需求选做。

## 按任务选择项目

在克隆仓库、装好依赖后，从仓库根目录运行。表中「回放」指用已有的输出重算指标；「离线运行」可以重新算一项实验，但用的是本地数据或程序生成的样本。

| 任务 | 首做入口 | 这条命令做什么 | 说明与结果 |
|---|---|---|---|
| 信号检测与估计 | `make run-project-signal-detection` | CPU 离线生成含噪信号，比较不同检测方法的误报和漏报 | [实验与输出](signal_detection/README.md) |
| 视觉目标检测 | 按[运行方法](vision_detection_comparison/README.md)准备后运行 `make run-project-vision-detection`，并传入 `ANNOTATIONS` 和 `IMAGES_DIR` | 用本地标注与图片重新跑 YOLO、DETR；需视觉依赖，首次加载可能下载权重 | [固定评价结果](vision_detection_comparison/VAL2017_RESULTS.md) |
| 空间感知 | `make run-project-spatial-perception` | CPU 离线生成相机与三维点，比较位姿、三角化和 BA 的误差 | [位姿、深度与 BA](spatial_perception/README.md) |
| 提示、LoRA 与工具流程 | `make run-project-prompt-comparison` | 复算旧日志分类分数，并运行只读工具流程；重跑模型另有入口 | [日志分类与运行记录](prompt_comparison/README.md) |
| 图文检索与生成 | `make run-project-image-text-retrieval` | CPU 离线计算合成图文的双向排名，输出 `metrics.json` 和对照图 | [检索、训练与生成入口](image_text_retrieval/README.md)、[直接回放旧描述](../docs/07_multimodal_llm/05_applications.md#caption-replay) |
| 音频事件与文本匹配 | `make run-project-audio-event-detection` | CPU 离线合成音频，输出检索指标、时间平移对照图与可试听的 WAV；真实录音另行准备 | [运行方法](audio_event_detection/README.md)、[真实录音基线](audio_event_detection/REAL_AUDIO_RESULTS.md)、[CLAP 对照](audio_event_detection/REAL_ENCODER_COMPARISON.md) |

## 项目怎样复用章节实践

动手练习可复用 `code/chXX_*/` 脚本或项目的基础入口，以章首页列出的路线与交付物为准，不为每个任务单独新建文件。例如，第 7 章可选择图文或音频项目的默认离线流程；同一项目中的真实编码器与生成任务另有运行条件。

当一个任务需要多个实验、指标、失败分析或综合报告时，再创建一个独立项目目录：

```text
projects/<project-name>/
├── README.md          # 默认命令、运行条件、实践路线与结果入口
├── main.py            # 统一入口，负责编排实验
├── experiment.py      # 项目特有的数据处理或实验逻辑
├── evaluate.py        # 指标和对照分析（需要时再添加）
└── outputs/           # 本地生成物，不提交
```

算法调用 `code/` 中已有的实现；项目目录保存数据处理、实验编排和评估。运行 `make test-projects` 可检查 `tests/projects/` 中的项目测试；其他测试见[维护说明](../docs/appendix/E_project_maintenance.md#测试维护规则)。

## 项目最低要求

每个章节项目至少应包含：

1. 一个明确的问题和输入输出；
2. 一个可运行的基线；
3. 一个关键因素的对照实验；
4. 一个能够解释本章主图的结果图；
5. 一个失败案例或限制说明；
6. 一段说明结果如何支持或修正本章核心结论。

项目后续可以逐步增加真实数据、更多基线、评估指标、资源约束和部署方案，但不要求第一版一次完成所有深度内容。

## 建议的项目层次

```text
选一个脚本或项目入口 → 比较两档配置 → 解释结果
    ↓
章节项目：多个实验 + 对照 + 指标 + 失败分析
    ↓
综合项目：跨章节串联表示、建模、应用和工程约束
```

综合项目不预设为 RAG 项目。它可以根据教程主线逐步演化为信息表示、注意力/预测、外部信息或工具接入、评估和部署权衡的完整系统。

## 项目路线图

当前六个项目的入口见上表；下面按学习问题说明组合路线，不重复登记各次运行的成绩或复核进度。

`signal_pattern_mining/` 与 `multimodal_system/` 是候选或规划目录，目前没有独立项目实现。项目按模态和系统复杂度继续深化：

### 第一阶段：检测与识别基线

```text
projects/
├── signal_detection/
├── vision_detection_comparison/
└── spatial_perception/
```

先建立传统信号检测和视觉目标检测的对照基础，验证“表示 → 检测 → 评估”的项目模板。

`spatial_perception/` 用合成相机继续比较投影、位姿估计、三角化、深度敏感性和多视图 Bundle Adjustment；具体规范约束、运行参数与误差见[空间感知项目](spatial_perception/README.md)。

### 项目候选：信号模式挖掘

第 2.8 节先使用 [`data_mining_patterns.py`](../code/ch02_optimization/data_mining_patterns.py) 做特征尺度对照，不立即创建 `signal_pattern_mining/` 项目目录。参数对照与错误解释见[正文](../docs/02_optimization/08_data_mining_patterns.md)。

满足以下条件后再升级为章节项目：

1. 比较原始尺度、标准化和稳健缩放，并做种子与样本扰动稳定性分析；
2. 至少比较一种中心聚类和一种密度或层次方法；
3. 把参考正常数据、阈值选择和最终测试集分开，避免用隐藏异常标签调参；
4. 增加半真实或真实传感器数据，并记录样本粒度、设备分组和时间泄漏风险；
5. 输出聚类稳定性、异常查准率/召回率和人工复核样本，而不是只展示二维降维图。

### 第二阶段：非视觉信号与跨模态表示

```text
projects/
├── audio_event_detection/
└── image_text_retrieval/
```

音频路径从可控事件的波形、频谱和 STFT 匹配开始，再按[真实录音方案](audio_event_detection/REAL_AUDIO_PLAN.md)进入类别原型与冻结 CLAP 对照。IMU 和振动只作为接口迁移说明，不在当前阶段扩成并行项目。

图文方向可分别做 [COCO 检索](image_text_retrieval/COCO_RETRIEVAL.md)、[投影训练](image_text_retrieval/REAL_ALIGNMENT.md)或[视觉生成](image_text_retrieval/README.md#generation-route)。COCO 检索的实测指标和错例见[结果报告](image_text_retrieval/COCO_RESULTS.md)。

两个项目共享 [`retrieval_metrics.py`](retrieval_metrics.py) 中的多正样本排名评价。图像侧与音频侧使用相同指标，但分别保留空间属性和时间属性，用于区分模态无关的对齐问题与具体信号表示造成的错误。

### 第三阶段：综合多模态系统与端侧验收

```text
projects/
└── multimodal_system/
```

综合多个章节，增加外部信息或工具接入，并设置一个明确的端侧配置作为验收环境。项目同时记录信号保真、跨模态对齐、任务输出、峰值内存、延迟和功耗；设备验收同时检查模型、运行时和硬件配置；表示质量用独立任务指标评价，运行速度与内存不能单独归因于表示效率。

这是后续规划，不是已有完整系统。当前 `image_text_retrieval/system_comparison.py` 只完成合成检索流程的质量与存储对照，不含 LLM 生成、真实设备峰值内存或功耗测量。设备验收方法见[第 8.6 节](../docs/08_llm_engineering/06_edge_multimodal_deployment.md)。

## 项目文档怎样分工

| 文档 | 保存什么 | 从哪里进入 |
|---|---|---|
| 项目 `README.md` | 默认命令、运行条件、预期输出、实践路线 | 本总览和章节正文 |
| 运行协议 | 数据准备、划分、模型版本、参数与复现步骤 | 项目首页 |
| 结果报告 | 实际配置、指标、错误案例、结论与未测范围 | 项目首页和对应协议 |
| 规划说明 | 尚未实现的任务及其完成条件 | 明确标为候选或规划，不混入默认命令 |

现有协议与报告保留原路径；本总览不复制报告中的分数。日常复跑的日志与机器记录写入项目 `outputs/`，不为每次运行新增一份导航文档。网站中的项目链接当前打开 GitHub 文档，代码链接用于查看实现，不作为教程正文。
