# 附录 G：术语表

本术语表解释 DSP、统计、深度学习、Transformer、LLM 和多模态中容易遇到或混淆的词。公式见[数学与符号参考](A_math_reference.md)，按章补基础见[数学前置表](A_math_reference.md#各章需要哪些数学基础)。

## 使用约定

- 中文正文优先使用“中文术语（英文，缩写）”作为首次定义，之后使用中文或公认缩写。
- 本教程统一使用“表示”，不把“表征”作为另一套概念；引用外部材料时可保留原词。
- `token` 在正文中保留英文。文本 token 可称“词元”，视觉 token 和信号 token 指模型序列单元，不一定对应自然语言词。
- 中文语境中的方案名称统一写作 Prompt、RAG、Agent；代码变量和英文句子遵循其自身大小写。
- Transformer 架构名称统一写作 Encoder-only、Encoder–Decoder、Decoder-only；论文原题除外。
- 单独写“推理”容易混淆时，应明确使用“统计推断”“模型推理”或“推理能力”。
- 矩阵使用粗体大写，向量使用粗体小写；完整符号规范在附录 A 维护。

## G.1 信号与信息处理

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **观测** | Observation | 传感器或数据源实际提供、可供算法处理的数据 | 真实物理状态 | [1.1 信号与读数](../01_dsp/01_signals.md#什么是信号) |
| **信号** | Signal | 随时间、空间或其他自变量变化并承载信息的量 | 文件格式、标签 | [1.1 信号与读数](../01_dsp/01_signals.md#什么是信号) |
| **样本值** | Sample | 连续信号在一个采样位置得到的数值 | 机器学习中的训练样本 | [1.1 信号与读数](../01_dsp/01_signals.md#什么是信号) |
| **采样率** | Sampling rate | 单位时间取得的样本值数量 | 模型推理吞吐量 | [1.2 采样率与混叠](../01_dsp/02_fourier.md#采样定理-nyquist定理) |
| **混叠** | Aliasing | 改变采样网格后，原本不同的频率结构产生相同离散观测的现象；需要结合带宽与前处理分析 | 所有压缩损失、patch 展平本身 | [1.2 采样](../01_dsp/02_fourier.md)、[7.4 空间采样](../07_multimodal_llm/04_high_resolution.md#sampling-and-patches) |
| **时间帧 / 分析窗口** | Frame / analysis interval | 从序列中截取的一段有限长度数据，用于局部分析 | 对帧内样本加权的窗函数、模型上下文窗口 | [1.4 局部频谱](../01_dsp/04_time_freq.md#对局部时间窗口分别计算频谱) |
| **窗函数** | Window function | 对分析区间内样本逐点加权的函数，如 Hann 窗；窗长和形状影响时频分析 | 时间帧本身、模型上下文窗口 | [1.4 加窗](../01_dsp/04_time_freq.md#窗函数怎样进入-stft-积分) |
| **噪声** | Noise | 观测中不属于目标信息的随机或结构化扰动 | 所有模型误差 | [1.5 白噪声和有色噪声](../01_dsp/05_random_signals.md#白噪声和有色噪声) |
| **信噪比** | Signal-to-noise ratio, SNR | 信号功率与噪声功率之比，必须说明估计方式和单位 | 模型准确率 | [1.6 信噪比](../01_dsp/06_signal_detection.md#信噪比-signal-to-noise-ratio-snr) |
| **变换** | Transform | 将输入改写成另一种表示。用 FFT 得到的频谱按固定规则计算；CNN 也可以用训练得到的卷积核把图像变成特征图 | 可逆的坐标变换只是其中一类 | [1.2 频谱分析](../01_dsp/02_fourier.md#频谱分析)、[3.2 训练卷积核](../03_deep_learning_fast/02_cnn_essence.md#实验-训练卷积核区分条纹方向与位置) |
| **频谱** | Spectrum | 信号在频率维度上的幅度、功率或复数系数表示 | 时频图 | [1.2 频谱分析](../01_dsp/02_fourier.md#频谱分析) |
| **时频表示** | Time-frequency representation | 同时描述时间位置和频率结构的表示 | 单个全局频谱 | [1.4 时频图](../01_dsp/04_time_freq.md#时频图怎样显示非平稳信号的变化) |
| **检测** | Detection | 在不确定观测下判断目标或事件是否存在 | 参数估计、目标定位 | [1.6 判定提示音是否存在](../01_dsp/06_signal_detection.md) |
| **判决阈值** | Decision threshold | 将统计量或分数转换为接受、拒绝等判决的工作点，需结合正负类与错误代价选择 | 分数天然是正确概率、检索第一名必然匹配 | [1.6 检测](../01_dsp/06_signal_detection.md)、[7.1 拒绝匹配](../07_multimodal_llm/01_vision_language.md#retrieval-rejection) |
| **估计** | Estimation | 根据观测推断未知参数或状态的数值 | 二元检测 | [1.7 从观测估计参数](../01_dsp/07_signal_estimation.md) |
| **特征** | Feature | 为任务提取或学习得到的可用变量 | 任意中间张量 | [2.8 从信号窗口构造特征](../02_optimization/08_data_mining_patterns.md#从信号窗口构造可比较的特征) |
| **表示** | Representation | 对对象信息的数值化描述，是特征、嵌入和隐藏状态的上位概念 | 单一固定算法 | [1.1 从采样值到文本向量](../01_dsp/01_signals.md#从采样值到文本向量-表示决定怎样计算) |
| **信源编码 / 译码** | Source coding / decoding | 去除或利用信源冗余，在码率与失真之间转换信息表示 | 神经网络 Encoder–Decoder 架构 | [1.1 信号编码与解码](../01_dsp/01_signals.md#从信号变换到编码与解码) |
| **信道编码 / 译码** | Channel coding / decoding | 加入并利用受控冗余，以检测或纠正传输错误 | 压缩、特征提取 | [1.1 信号编码与解码](../01_dsp/01_signals.md#从信号变换到编码与解码) |
| **状态** | State | 概括系统当前信息、并影响后续演化的变量 | 模型参数 | [3.5 序列与递推状态](../03_deep_learning_fast/05_sequence_models_and_1d_signals.md) |

## G.2 学习、统计与优化

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **数据集** | Dataset | 按明确口径收集的一组样本及其元数据 | 单个 batch | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **训练样本** | Training example | 机器学习中一次训练使用的输入及可选目标 | 信号中的一个采样值 | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **标签** | Label | 监督学习中作为目标或标注的离散或连续信息 | 模型生成的自由文本 | [2.5 用类别标签学习概率](../02_optimization/05_linear_logistic_regression.md#逻辑回归) |
| **模型** | Model | 用参数化结构描述输入、输出或数据分布的计算对象 | 完整业务系统 | [2.1 拟合模型](../02_optimization/01_gradient_descent.md#从含噪样本到模型、损失与参数更新) |
| **参数** | Parameter | 由训练或估计过程更新的模型变量 | 人工设置的超参数 | [2.1 拟合模型](../02_optimization/01_gradient_descent.md#从含噪样本到模型、损失与参数更新) |
| **超参数** | Hyperparameter | 在训练前或训练外部选择的配置，如学习率、窗口大小 | 训练得到的权重 | [2.1 选择学习率](../02_optimization/01_gradient_descent.md#实验-用验证误差选学习率-再评价测试结果) |
| **目标函数** | Objective | 优化过程要最小化或最大化的总体数学目标 | 单样本损失 | [2.1 拟合模型](../02_optimization/01_gradient_descent.md#从含噪样本到模型、损失与参数更新) |
| **损失函数** | Loss | 为最小化优化而定义的标量函数，可由预测误差、负代理目标及正则项构成 | 原始奖励、所有业务评价指标 | [2.1 拟合模型](../02_optimization/01_gradient_descent.md#从含噪样本到模型、损失与参数更新)、[5.5 反馈怎样进入损失](../05_llm_basics/05_rl_alignment.md#这些反馈怎样变成损失和参数更新) |
| **先验分布** | Prior distribution | 在指定概率模型中，结合当前观测之前对未知参数等变量规定的分布 | Prompt 中任意背景文字、所有结构假设 | [1.7 贝叶斯估计](../01_dsp/07_signal_estimation.md#贝叶斯估计) |
| **后验分布** | Posterior distribution | 在指定模型下结合先验与观测似然得到的条件分布 | 模型任意 softmax 输出、一次前向计算 | [1.7 贝叶斯估计](../01_dsp/07_signal_estimation.md#贝叶斯估计) |
| **正则化** | Regularization | 在任务拟合之外引入约束或惩罚以限制解的选择；参数惩罚可在特定模型下解释为先验 | 优化器、保证泛化改善 | [2.5 MAP 与 L2](../02_optimization/05_linear_logistic_regression.md#map-regularization) |
| **梯度** | Gradient | 标量函数对变量的一阶偏导数组成的向量 | 参数更新量本身 | [2.1 梯度与学习率](../02_optimization/01_gradient_descent.md#梯度和学习率怎样决定下一组参数) |
| **最小均方算法** | Least Mean Squares, LMS | 用当前样本的线性预测残差构造平方损失梯度并逐步更新参数的方法 | 最小二乘闭式解、MMSE 后验均值 | [2.2 LMS 更新](../02_optimization/02_adaptive_optimizers.md#lms-update) |
| **指数移动平均** | Exponential moving average, EMA | 用固定衰减系数递推聚合当前输入与历史状态，旧输入权重按幂衰减 | Adam 的完整更新、贝叶斯后验更新 | [2.2 梯度平滑](../02_optimization/02_adaptive_optimizers.md#momentum) |
| **反馈** | Feedback | 用于检查输出或行动并影响后续计算、决策或更新的信息 | 必然执行参数训练 | [5.5 示范、偏好与程序评分](../05_llm_basics/05_rl_alignment.md#预训练目标与应用目标不同) |
| **参数更新** | Parameter update | 优化器按梯度、学习率及内部状态等改变可训练参数的步骤 | 追加上下文、更新 KV cache 或仅记录评分 | [2.1 梯度与学习率](../02_optimization/01_gradient_descent.md#梯度和学习率怎样决定下一组参数) |
| **优化** | Optimization | 在约束下寻找使目标函数更优的变量 | 模型训练的全部流程 | [2.1 梯度与学习率](../02_optimization/01_gradient_descent.md#梯度和学习率怎样决定下一组参数) |
| **训练** | Training | 用数据和目标函数更新模型参数的过程 | 模型推理 | [2.1 拟合模型](../02_optimization/01_gradient_descent.md#从含噪样本到模型、损失与参数更新) |
| **训练集** | Training set | 用于拟合模型参数的数据；需拟合的前处理也在此集估计 | 用于选配置的验证集 | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **验证集** | Validation set | 用于选择超参数和模型版本、不直接更新参数的数据 | 最终测试集 | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **测试集** | Test set | 在方案冻结后估计泛化性能的数据 | 反复调参的数据 | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **泛化** | Generalization | 模型在训练数据之外保持任务性能的能力 | 记住训练样本 | [2.1 数据划分](../02_optimization/01_gradient_descent.md#训练、验证和测试数据分别做什么) |
| **统计推断** | Statistical inference | 根据样本对总体、参数或假设作出概率性判断 | 模型前向计算 | [1.7 观测与参数估计](../01_dsp/07_signal_estimation.md) |
| **概率校准** | Probability calibration | 检查预测概率与有标签样本中的事件频率是否相符，并按校准数据调整概率的过程 | 提高分类准确率、将任意相似度直接当作事实概率 | [5.6 概率评分](../05_llm_basics/06_evaluation.md#probability-calibration) |
| **消融实验** | Ablation study | 固定其他条件、移除或替换一个因素以判断其作用 | 同时改变多项配置的比较 | [5.2 固定预算比较数据配比](../05_llm_basics/02_training_data.md#固定-token-预算-比较来源采样比例) |

## G.3 深度学习与 Transformer

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **张量** | Tensor | 带有一个或多个轴的数值数组 | 特定深度学习框架对象 | [3.2 卷积输入与特征图](../03_deep_learning_fast/02_cnn_essence.md#cnn的基本结构) |
| **批量** | Batch | 一次并行送入模型的一组训练样本或请求 | 完整数据集 | [2.1 每步使用多少样本](../02_optimization/01_gradient_descent.md#三种梯度估计) |
| **通道** | Channel | 同一位置上的不同测量或特征维度 | 注意力头 | [4.4 FFN 改变特征通道](../04_transformer/04_architecture.md) |
| **token** | Token | 被模型作为一个序列位置处理的离散或连续单元 | 只等同于自然语言单词 | [5.1 文本怎样变成输入向量](../05_llm_basics/01_pretraining.md#tokenization-把文字变成数字) |
| **分词** | Tokenization | 把文本转换为 token 序列及其 ID 的过程 | 嵌入查表 | [5.1 文本怎样变成输入向量](../05_llm_basics/01_pretraining.md#tokenization-把文字变成数字) |
| **嵌入** | Embedding | 把离散对象或高维对象映射到连续向量空间的表示 | 所有中间表示 | [5.1 文本怎样变成输入向量](../05_llm_basics/01_pretraining.md#tokenization-把文字变成数字) |
| **隐藏表示** | Hidden representation | 模型中间层产生、供后续层继续处理的表示 | 最终概率输出 | [3.1 固定特征与隐藏层](../03_deep_learning_fast/01_why_deep_learning.md#固定特征怎样影响分类结果) |
| **logit** | Logit | softmax 或 sigmoid 之前的未归一化分数 | 概率 | [4.4 词表输出分数](../04_transformer/04_architecture.md#representation-to-token) |
| **编码器** | Encoder | 把输入映射为供后续预测、生成或重建使用的中间表示 | 通信编码器、文本编码格式 | [3.4 编码器—解码器与像素网格](../03_deep_learning_fast/04_image_segmentation.md#编码器—解码器怎样把表示恢复到像素网格) |
| **解码器** | Decoder | 根据中间表示和可选条件产生目标空间输出的模块，不要求是编码器的严格逆映射 | 通信译码器、文件解码器、所有任务输出层 | [3.4 编码器—解码器与像素网格](../03_deep_learning_fast/04_image_segmentation.md#编码器—解码器怎样把表示恢复到像素网格) |
| **任务头** | Task head | 把中间表示映射为类别、框、数值等特定任务输出的模块 | 一律称为解码器 | [3.3 从分类输出到检测框](../03_deep_learning_fast/03_yolo_detection.md) |
| **相机内参** | Camera intrinsics | 把归一化相机坐标映射到像素坐标的参数，如焦距和主点 | 相机在世界中的位置与朝向 | [选读：针孔投影与相机内参](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#针孔相机怎样把三维点投影为二维像素) |
| **相机外参 / 位姿** | Camera extrinsics / pose | 描述世界坐标与相机坐标之间旋转和平移关系的参数 | 相机内参、物体自身姿态 | [选读：针孔投影与坐标变换](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#针孔相机怎样把三维点投影为二维像素) |
| **深度** | Depth | 三维点沿约定相机坐标轴的距离；必须说明坐标系、尺度和有效范围 | 欧氏距离、视差、图像亮度 | [选读：单目、双目和多视图深度](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#单目、双目与多视图深度的证据来源不同) |
| **视差** | Disparity | 校正双目图像中同一三维点的水平像素位置差 | 深度本身、光流 | [选读：单目、双目和多视图深度](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#单目、双目与多视图深度的证据来源不同) |
| **PnP** | Perspective-n-Point | 根据已知三维点及其二维像素对应估计相机位姿的问题 | 从普通图像直接建立三维地图 | [选读：PnP 求相机位姿](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#pnp-解决的是已知三维点下的相机位姿) |
| **三角化** | Triangulation | 根据已知相机位姿和跨视图二维对应估计三维点 | 三角网格化、PnP | [选读：用多条视线恢复三维点](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#三角化利用多条视线恢复三维点) |
| **运动恢复结构** | Structure from Motion, SfM | 从多张重叠图像联合估计相机位姿和稀疏三维结构 | 稠密表面重建、在线 SLAM 的全部流程 | [选读：SfM 恢复相机和稀疏结构](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#sfm-怎样联合恢复相机和稀疏结构) |
| **多视图立体** | Multi-View Stereo, MVS | 在相机参数已知或已估计时，从多视图对应恢复稠密深度或表面 | 稀疏 SfM、单目深度预测 | [选读：MVS 恢复稠密表面](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#mvs-怎样从稀疏点走向稠密表面) |
| **光束法平差** | Bundle Adjustment, BA | 通过重投影残差联合优化相机参数与三维点 | 只优化单张图像、模型反向传播的统称 | [选读：SfM 中的联合优化](../03_deep_learning_fast/extensions/vision_geometry_and_3d.md#sfm-怎样联合恢复相机和稀疏结构) |
| **提示驱动分割** | Promptable segmentation | 根据点、框或掩码等视觉提示产生候选二维区域的任务 | 文本生成 Prompt、深度估计、三维重建 | [3.4 SAM 与视觉提示](../03_deep_learning_fast/04_image_segmentation.md#sam-怎样把图像表示与视觉提示组合成候选掩码) |
| **注意力** | Attention | 根据查询与键的关系，对值进行数据依赖加权聚合的机制 | 可直接解释模型因果依据的证明 | [4.1 自注意力计算](../04_transformer/01_attention.md#three-position-aggregation) |
| **自注意力** | Self-attention | 查询、键和值来自同一序列的注意力 | 交叉注意力 | [4.1 自注意力计算](../04_transformer/01_attention.md#three-position-aggregation) |
| **交叉注意力** | Cross-attention | 查询与键值来自不同序列或模态的注意力 | 任意多模态融合 | [7.3 文本解码器读取视觉序列](../07_multimodal_llm/03_multimodal_architecture.md#文本解码器怎样读取独立视觉序列) |
| **查询、键、值** | Query, Key, Value; Q/K/V | 注意力中定义检索需求、匹配依据和聚合内容的投影表示 | 数据库中固定字段 | [4.1 Q/K 匹配，V 提供内容](../04_transformer/01_attention.md#为什么需要-q-k-v) |
| **注意力掩码** | Attention mask | 限制哪些序列位置可以直接建立注意力连接的矩阵或规则 | 权重剪枝 | [4.1 Mask 与聚合](../04_transformer/01_attention.md#q-k-点积、softmax-与-value-加权和) |
| **因果掩码** | Causal mask | 禁止当前位置读取未来 token 的注意力掩码 | 通用稀疏注意力 | [4.4 架构与可见范围](../04_transformer/04_architecture.md#三种主流-transformer-架构) |
| **位置编码** | Positional encoding | 向序列表示注入顺序或相对位置信息的方法 | token ID | [4.3 为什么需要位置编码](../04_transformer/03_positional_encoding.md) |
| **上下文窗口** | Context window | 单次模型计算能够接收的 token 范围 | DSP 的时间窗口 | [8.2 长上下文与缓存](../08_llm_engineering/02_inference_optimization.md#长上下文怎样分别改变输入、连接与缓存) |
| **自回归** | Autoregressive | 把已知历史作为条件，逐步预测后续变量或 token | 必然使用 RNN | [5.1 训练与逐步生成](../05_llm_basics/01_pretraining.md#预训练-在无标注文本上学习) |
| **模型推理** | Model inference | 固定参数后执行模型前向计算并得到输出的过程 | 统计推断、推理能力 | [8.2 首轮处理与逐步生成](../08_llm_engineering/02_inference_optimization.md#prefill-处理输入-decode-逐步生成-token) |
| **KV cache** | Key-value cache | 自回归生成时缓存历史层的键和值，避免重复计算 | 通用结果缓存 | [8.2 缓存历史 Key/Value](../08_llm_engineering/02_inference_optimization.md) |
| **Prefill** | Prefill | 处理完整输入上下文并建立初始 KV cache 的阶段 | 逐 token 解码 | [8.2 首轮处理与逐步生成](../08_llm_engineering/02_inference_optimization.md#prefill-处理输入-decode-逐步生成-token) |
| **Decode** | Decode | 自回归生成中逐步产生新 token 的推理阶段 | Transformer Decoder 模块、tokenizer 的文本解码 | [8.2 首轮处理与逐步生成](../08_llm_engineering/02_inference_optimization.md#prefill-处理输入-decode-逐步生成-token) |

## G.4 LLM 训练与应用

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **预训练** | Pretraining | 在大规模数据上学习通用表示和预测能力的训练阶段 | 针对业务任务的微调 | [5.1 训练与逐步生成](../05_llm_basics/01_pretraining.md#预训练-在无标注文本上学习) |
| **下一 token 预测** | Next-token prediction | 给定已有 token，学习后续 token 条件分布的训练目标 | 保证事实正确 | [5.1 训练与逐步生成](../05_llm_basics/01_pretraining.md#预训练-在无标注文本上学习) |
| **预测** | Prediction | 计算目标变量或后续 token 的条件分布或估计 | 展开完整输出序列 | [5.1 训练与逐步生成](../05_llm_basics/01_pretraining.md#预训练-在无标注文本上学习) |
| **生成** | Generation | 反复预测、选择并追加 token，形成序列输出的过程 | 单次前向预测 | [5.1 训练与逐步生成](../05_llm_basics/01_pretraining.md#预训练-在无标注文本上学习) |
| **采样** | Sampling | 从模型给出的概率分布中选择输出的策略 | 数据采样率 | [选读：采样与温度](../05_llm_basics/extensions/tokenization_and_sampling.md#固定-logits-比较温度、top-k-与-top-p) |
| **温度** | Temperature | 缩放 logits、改变采样分布尖锐程度的参数 | 模型事实可靠性开关 | [选读：采样与温度](../05_llm_basics/extensions/tokenization_and_sampling.md#固定-logits-比较温度、top-k-与-top-p) |
| **指令微调** | Instruction tuning | 用指令—响应数据训练模型遵循任务描述 | 偏好对齐的全部过程 | [5.4 指令—回答监督](../05_llm_basics/04_finetuning.md#用指令—回答样本计算回答-token-的损失) |
| **偏好对齐** | Preference alignment | 用人类或模型偏好信号调整模型行为 | 跨模态表示对齐 | [5.5 示范、偏好与程序评分](../05_llm_basics/05_rl_alignment.md#预训练目标与应用目标不同) |
| **奖励** | Reward | 验证器、环境或奖励模型对回答或行动给出的评分 | LMS 幅值残差、任务全部质量或直接的参数更新量 | [5.5](../05_llm_basics/05_rl_alignment.md#奖励模型-拟合偏好比较) |
| **优势** | Advantage | 相对于基线的回报估计；本教程 GRPO 算例使用组内标准化奖励构造 | 原始奖励、回答正确性的证明 | [5.5](../05_llm_basics/05_rl_alignment.md#grpo) |
| **GRPO** | Group Relative Policy Optimization | 用同一提示的组内奖励构造相对优势，并以策略概率比等构造更新目标的方法 | 奖励来源、投票选择或运行工具本身 | [5.5](../05_llm_basics/05_rl_alignment.md#grpo) |
| **可验证奖励训练** | Reinforcement learning with verifiable rewards, RLVR | 由答案检查、代码测试等程序规则提供奖励的训练设置 | GRPO 的同义词或全部事实正确性保证 | [训练目标专题](../05_llm_basics/extensions/alignment_details.md#基于可验证奖励的训练) |
| **交互式策略训练** | Agentic RL | 利用多步行动、环境观察和奖励训练模型策略的组织方式 | 参数固定的工具循环或单一优化算法 | [轨迹训练专题](../05_llm_basics/extensions/agentic_rl.md) |
| **Prompt** | Prompt | 提供给模型的指令、上下文、示例和输入组合 | 模型参数 | [6.1 任务、背景与输出格式](../06_llm_applications/01_prompt_engineering.md#在提示中写清任务、背景和输出格式) |
| **系统 Prompt** | System prompt | 用于声明角色、规则和高层约束的输入消息 | 安全边界的充分保证 | [6.1 提示和消息组织](../06_llm_applications/01_prompt_engineering.md) |
| **上下文学习** | In-context learning, ICL | 不更新参数，仅通过上下文中的说明和示例改变当前任务行为 | 微调 | [6.1 上下文学习和微调](../06_llm_applications/01_prompt_engineering.md#in-context-learning-vs-微调) |
| **微调** | Fine-tuning | 在预训练模型基础上继续更新部分或全部参数 | Prompt 调整 | [6.2 怎样判断要不要训练](../06_llm_applications/02_finetuning.md#为什么需要微调) |
| **参数高效微调** | Parameter-efficient fine-tuning, PEFT | 只训练少量新增或选定参数的微调方法集合 | 单指 LoRA | [选读：参数高效微调方法](../05_llm_basics/extensions/finetuning_survey.md) |
| **检索增强生成** | Retrieval-augmented generation, RAG | 推理时检索外部证据并把它加入生成上下文的系统方案 | 把知识永久写入参数 | [6.3 RAG 工作流程](../06_llm_applications/03_rag.md#rag-的工作流程) |
| **Agent** | Agent | 让模型在状态、工具和控制流程中选择动作的系统模式 | 任何一次工具调用 | [6.4 模型如何调用工具](../06_llm_applications/04_agent.md) |
| **工具调用** | Tool calling | 模型按约定结构请求外部函数或服务执行操作 | 工具执行结果必然正确 | [6.4 从结构化请求到工具执行](../06_llm_applications/04_agent.md#工具调用请求怎样变成查询、计算和写操作) |
| **幻觉** | Hallucination | 输出流畅但缺少证据、与事实或给定上下文冲突的内容 | 所有预测错误 | [7.6 核对生成内容的图像依据](../07_multimodal_llm/06_case_studies.md#生成对照-细节遗漏与无依据补充怎样区分) |
| **依据约束** | Grounding | 让输出可以追溯到输入、检索证据、工具结果或可验证状态 | 只在 Prompt 中要求“不要编造” | [6.3 资料版本、权限和引用](../06_llm_applications/03_rag.md#rag-vs-微调-如何选择) |
| **推理能力** | Reasoning capability | 模型在多步约束下形成有效中间关系并得到答案的能力 | 模型推理阶段本身 | [7.5 视觉问答错误分类](../07_multimodal_llm/05_applications.md#视觉问答) |

## G.5 多模态与对齐

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **模态** | Modality | 由采集方式和信息结构区分的数据类型，如文本、图像、音频或 I/Q | 单个文件扩展名 | [7.2 不同信号与文本](../07_multimodal_llm/02_signal_language_alignment.md) |
| **模态编码器** | Modality encoder | 把某种模态观测转换为向量或 token 序列的模块 | 完整多模态系统 | [7.1 视觉表示与图文对齐](../07_multimodal_llm/01_vision_language.md) |
| **投影器** | Projector | 把模态表示映射到目标维度或空间的接口模块 | 必然完成语义对齐 | [7.3 视觉向量接入语言模型](../07_multimodal_llm/03_multimodal_architecture.md#qwen-怎样把-240-个视觉向量填进输入序列) |
| **视觉 token** | Visual token | 由图像 patch、区域或压缩视觉表示形成的序列单元 | 文本词元 | [7.3 视觉向量接入语言模型](../07_multimodal_llm/03_multimodal_architecture.md#qwen-怎样把-240-个视觉向量填进输入序列) |
| **信号 token** | Signal token | 由波形窗口、时频块、事件片段或学习压缩得到的序列单元 | 原始采样值 | [7.2 信号 token 序列接口](../07_multimodal_llm/02_signal_language_alignment.md#_2-序列接口-把信号-token-接入-llm) |
| **时间同步** | Temporal synchronization | 把不同来源的观测对应到同一时间轴，例如让拍手声和手掌接触的画面落在同一时刻 | 空间配准、语义对齐 | [7.2 三种对应](../07_multimodal_llm/02_signal_language_alignment.md#时间同步、空间配准与语义对齐分别对应什么) |
| **空间配准** | Spatial registration | 建立两套坐标之间的变换，使同一物理点或区域能在两份观测中对应起来 | 两段观测的时间同步 | [7.2 三种对应](../07_multimodal_llm/02_signal_language_alignment.md#时间同步、空间配准与语义对齐分别对应什么) |
| **语义对齐** | Semantic alignment | 建立信号内容与描述之间的对应，例如让一段扫频信号匹配「频率逐渐升高」，而不是「频率逐渐降低」 | 时间同步、空间配准、偏好对齐 | [7.2 三种对应](../07_multimodal_llm/02_signal_language_alignment.md#时间同步、空间配准与语义对齐分别对应什么) |
| **表示对齐** | Representation alignment | 让不同模态或来源的表示可以比较，例如把录音与文字编码成向量，让对应的向量相似度更高 | 单纯把向量维度变成一样、偏好对齐 | [7.2 共享向量空间](../07_multimodal_llm/02_signal_language_alignment.md#_1-双编码器-对齐到共享向量空间) |
| **融合** | Fusion | 在特征、token、注意力或决策层组合多种信息 | 对齐；融合前不一定已对齐 | [7.3 传感器与注意力融合](../07_multimodal_llm/03_multimodal_architecture.md#sensor-fusion-and-attention) |
| **对比学习** | Contrastive learning | 拉近匹配样本表示、拉远不匹配样本表示的训练方式 | 只有二分类损失 | [7.1 视觉表示与图文对齐](../07_multimodal_llm/01_vision_language.md) |
| **零样本** | Zero-shot | 不使用目标任务标注样本进行专门训练而直接评测 | 模型从未见过相关概念 | [6.1 无示例与四条例子对照](../06_llm_applications/01_prompt_engineering.md) |
| **跨模态检索** | Cross-modal retrieval | 用一种模态的查询检索另一种模态的匹配对象 | 生成式问答 | [7.5 图像检索](../07_multimodal_llm/05_applications.md#图像检索) |
| **高分辨率处理** | High-resolution processing | 在保留细节与控制 token 成本之间选择缩放、分块或动态策略 | 单纯放大图像 | [7.4 图像缩放与分块](../07_multimodal_llm/04_high_resolution.md) |
| **联合验收** | Joint acceptance | 同时检查信号、对齐、任务和系统资源指标 | 只报告一个综合分数 | [8.6 多模态设备验证](../08_llm_engineering/06_edge_multimodal_deployment.md) |

## G.6 工程、评估与部署

| 规范术语 | 英文 / 缩写 | 本教程中的含义 | 不要混同 | 讲解入口 |
| --- | --- | --- | --- | --- |
| **基线** | Baseline | 在相同数据和条件下作为比较起点的可复现方案 | 随意选取的旧结果 | [8.1 比较基线与任务真值](../08_llm_engineering/04_evaluation_benchmark.md#baseline-reference-truth) |
| **评价指标** | Metric | 按明确规则计算、用于观察某一性质的数值 | 完整业务目标 | [5.6 按任务选择评分](../05_llm_basics/06_evaluation.md#按知识、解题、代码、指令与安全任务组织评测) |
| **基准测试** | Benchmark | 固定数据、任务、配置和指标的可重复比较过程 | 单次运行结果 | [8.1 比较基线与任务真值](../08_llm_engineering/04_evaluation_benchmark.md#baseline-reference-truth) |
| **回归集** | Regression set | 用于检查修改是否破坏既有能力的一组固定案例 | 训练集 | [8.1 修改后重测回归集](../08_llm_engineering/04_evaluation_benchmark.md#将测量记录接入运行控制) |
| **量化** | Quantization | 用较低精度或离散数值表示权重、激活或信号 | 保证加速 | [8.3 模型量化](../08_llm_engineering/01_quantization_distillation.md) |
| **剪枝** | Pruning | 删除权重、通道、层或其他结构以减少模型规模或计算 | 无硬件支持也必然降延迟 | [8.3 剪枝与稀疏化](../08_llm_engineering/01_quantization_distillation.md#剪枝与稀疏化) |
| **蒸馏** | Distillation | 用教师模型的输出或中间信息训练较小学生模型 | 无损模型复制 | [8.3 用教师输出训练学生模型](../08_llm_engineering/01_quantization_distillation.md#用教师输出训练较小的学生模型) |
| **延迟** | Latency | 一个请求或处理阶段从开始到完成经历的时间 | 吞吐量 | [8.2 推理指标](../08_llm_engineering/02_inference_optimization.md#同时记录-ttft、生成间隔、吞吐与峰值显存) |
| **吞吐量** | Throughput | 单位时间完成的样本、请求或 token 数量 | 单请求延迟 | [8.2 推理指标](../08_llm_engineering/02_inference_optimization.md#同时记录-ttft、生成间隔、吞吐与峰值显存) |
| **首 token 延迟** | Time to first token, TTFT | 从请求到达测量起点至首个输出 token 可见的时间 | 完整生成耗时 | [8.2 推理指标](../08_llm_engineering/02_inference_optimization.md#同时记录-ttft、生成间隔、吞吐与峰值显存) |
| **逐 token 间隔** | Inter-token latency, ITL | 相邻两个可观察输出 token 之间的时间差 | 从请求开始等首个 token 的时间 | [8.2 推理指标](../08_llm_engineering/02_inference_optimization.md#同时记录-ttft、生成间隔、吞吐与峰值显存) |
| **每个输出 token 的平均耗时** | Time per output token, TPOT | 若排除首 token，用首个到最后一个 token 的耗时除以输出间隔数 | 单个间隔或完整请求耗时 | [8.2 推理指标](../08_llm_engineering/02_inference_optimization.md#同时记录-ttft、生成间隔、吞吐与峰值显存) |
| **实时因子** | Real-time factor, RTF | 处理耗时与输入时长之比，RTF 小于 1 通常表示可跟上单路实时输入 | 固定毫秒延迟 | [8.6 多模态设备验证](../08_llm_engineering/06_edge_multimodal_deployment.md) |
| **峰值内存** | Peak memory | 完整运行期间达到的最大内存或显存占用 | 模型文件大小 | [8.6 峰值内存的组成](../08_llm_engineering/06_edge_multimodal_deployment.md#峰值内存中的权重、缓存与中间张量) |
| **端侧部署** | On-device / edge deployment | 在终端、嵌入式或靠近数据源的受限设备上运行系统 | 只等同于手机部署 | [8.6 多模态设备验证](../08_llm_engineering/06_edge_multimodal_deployment.md) |
| **服务等级目标** | Service-level objective, SLO | 对延迟、可用性或正确率等服务指标设定的可检查目标 | 内部实现方案 | [选读：SLO 与成本优化](../08_llm_engineering/extensions/operations_research_serving.md) |
| **降级** | Degradation / fallback | 主方案不可用或超预算时切换到能力较低但可控的路径 | 静默返回错误答案 | [8.5 运行控制与版本恢复](../08_llm_engineering/05_production_system.md#监控触发与版本恢复) |
| **灰度发布** | Canary release | 先向有限流量发布新版本并观察指标，再决定是否扩大 | 离线测试的替代品 | [8.5 运行控制与版本恢复](../08_llm_engineering/05_production_system.md#监控触发与版本恢复) |

## 容易混淆的五组概念

### 表示、特征、嵌入与 token

“表示”是上位概念；“特征”强调任务可用的变量；“嵌入”强调映射到连续向量空间；“token”强调序列中的处理单元。文本 token 通常是离散符号或 ID，经嵌入层得到向量；视觉或信号语境中的连续 token，常指一个序列位置上的特征向量。阅读时应区分离散单元、单元的向量表示和序列位置，不能把“token 本身不是向量”套用于所有模态。

### 预测、生成、模型推理与推理能力

预测给出目标变量或下一个 token 的分布；生成反复调用预测形成序列；模型推理是执行模型计算的阶段；推理能力描述模型解决多步问题的能力。四者不能互换。

### 表示对齐、偏好对齐与融合

表示对齐建立模态或来源之间的对应关系；偏好对齐调整模型行为与偏好或规范的关系；融合把多种信息组合起来。系统可以先对齐再融合，也可以在联合训练中同时学习，但评价指标不同。

### 信号检测与目标检测

信号检测通常判断目标信号或事件是否存在；计算机视觉目标检测还要输出类别和空间位置。二者共享阈值、误报、漏报和 ROC / PR 等思想，但输入、输出和匹配规则不同。

### 解码器、Decode 阶段与文本解码

解码器是把中间表示转换为目标输出的组件角色；Transformer Decoder 是该角色的一种特定架构实现。Decode 是自回归服务中逐 token 生成的执行阶段，Decoder-only 模型的 Prefill 和 Decode 通常运行同一组模型参数。tokenizer 的文本解码则是把 token ID 转回文本符号的确定性映射。三者名称相近，但组件、执行阶段和符号转换不能互换。

发现术语定义不清或跨章用法不一致时，可按[术语表维护规则](E_project_maintenance.md#术语表维护规则)提交修订。
