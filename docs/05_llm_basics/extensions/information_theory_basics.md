# 选读：用概率算例连接预测、压缩与多模态对应

**前置阅读：** [5.1 预训练](../01_pretraining.md)中的下一 token 目标与生成。接下来用概率算例计算预测分布的编码代价，再比较压缩对不同任务的影响。熵、KL 和互信息的符号查[附录 A](../../appendix/A_math_reference.md)。

## 给常见事件更短的理想码长

离散事件 x 的理想信息量为 $-\log_2 P(x)$ bits；分布 P 下的平均值是熵。概率为 1/2、1/4、1/4 时，可用长度为 1、2、2 的前缀码，平均为 1.5 bits/事件。

一般概率对应的负对数值未必为整数。理想码长不是每个符号可直接写出的比特串；实际编码还有取整、块长、模型与容器开销。[Shannon 的通信理论](https://web.mit.edu/6.441/spring05/reading/shannon1948.pdf)讨论统计结构如何影响编码与传输；本页只计算理想代价，不实现压缩器。

## 同一数据，换预测分布会增加多少代价

若真实分布为 P，按 Q 计分，则

$$
H_2(P,Q)=H_2(P)+D_{\mathrm{KL},2}(P\|Q).
$$

这里统一使用以 2 为底的对数，结果为 bits。P 有正概率的位置若 Q 为零，交叉熵与 KL 为无穷；P 为零的项按零贡献处理。

下面用 P=(0.5,0.25,0.25)、Q=(0.25,0.5,0.25) 比较。函数只接受相同长度、有限、非负、归一化的一维离散分布。

```python
import numpy as np

def distribution(values):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or values.size == 0
            or not np.isfinite(values).all() or (values < 0).any()
            or not np.isclose(values.sum(), 1.0, rtol=0, atol=1e-10)):
        raise ValueError("provide a normalized finite distribution")
    return values

def coding_cost(p, q):
    p, q = distribution(p), distribution(q)
    if p.shape != q.shape:
        raise ValueError("support sizes must match")
    active = p > 0
    entropy = float(-np.sum(p[active] * np.log2(p[active])))
    cross_entropy = (
        float("inf") if (q[active] == 0).any()
        else float(-np.sum(p[active] * np.log2(q[active])))
    )
    return entropy, cross_entropy, cross_entropy - entropy

p = [0.5, 0.25, 0.25]
q = [0.25, 0.5, 0.25]
entropy, cross_entropy, kl = coding_cost(p, q)
print("熵、交叉熵、KL（bits）", entropy, cross_entropy, kl)
print("对应困惑度", 2 ** cross_entropy)
assert np.allclose([entropy, cross_entropy, kl], [1.5, 1.75, 0.25])

paired = np.diag([0.5, 0.5])
shuffled = np.full((2, 2), 0.25)

def pairing_information(joint):
    joint = np.asarray(joint, dtype=float)
    if joint.ndim != 2 or 0 in joint.shape:
        raise ValueError("provide a nonempty joint table")
    distribution(joint.ravel())
    marginal_x = joint.sum(axis=1)
    marginal_y = joint.sum(axis=0)
    hy = coding_cost(marginal_y, marginal_y)[0]
    hxy = coding_cost(joint.ravel(), joint.ravel())[0]
    hx = coding_cost(marginal_x, marginal_x)[0]
    conditional = hxy - hx
    return conditional, hy - conditional

print("配对与打乱后的 条件熵/互信息", pairing_information(paired),
      pairing_information(shuffled))
assert np.allclose(pairing_information(paired), [0, 1])
assert np.allclose(pairing_information(shuffled), [1, 0])
```

**只改预测分布，比较编码代价。** 将 Q 改成 P，再改成均匀分布，保存三组交叉熵与 KL。保持 P 不变，解释预测分布错配带来的额外代价；这个已知 P 的算例不是模型训练成绩。

## 下一 token 损失为什么能联系编码代价

语言数据的 P 是数据生成过程中的真实条件分布，通常未知。训练每个位置观测到一个后继 token y，模型 Q 给出其概率，样本损失为负对数概率；许多位置的平均损失估计对应数据上的预测代价。实际目标与因果 Mask 见 [5.1](../01_pretraining.md)。

使用自然对数计算平均损失 L 时，PPL=exp(L)；使用 bits 时，PPL=2^L。上例 1.75 bits 对应约 3.364 的困惑度。PPL 是平均负对数概率的指数化，不是实际候选 token 数。比较必须固定数据、分词器、上下文与计分位置；PPL 改善不能替代事实核验和任务评价。

KL 有方向，不是对称距离。对同一有限支持均为正的 P/Q，Jensen 不等式给出：

$$
D_{\mathrm{KL}}(P\|Q)
=\mathbb E_P\left[-\log\frac{Q(X)}{P(X)}\right]
\geq-\log\mathbb E_P\left[\frac{Q(X)}{P(X)}\right]
=0.
$$

由此交叉熵不小于熵；这里两式使用同一对数底。偏好优化里的参考策略 KL 及其符号约定见[PPO、DPO 与 GRPO 的目标](alignment_details.md)，不在本页重复训练流程。

## 接收熵与可恢复信息为什么不同

**问题：** 接收信号被加性高斯白噪声（AWGN）污染。

$$y[n] = x[n] + w[n]$$

其中 $w[n]$ 是AWGN。

增大 AWGN 方差后，接收值的分布通常更分散，恢复发送符号也更容易出错。需要分别观察接收值有多不确定，以及它保留了多少关于发送符号的信息。

用一个离散例子区分这两件事：发送等概率的 0、1 比特，以概率 $p$ 独立翻转，得到接收比特。两种误码率下，接收端仍等概率看到 0 或 1：

| 翻转概率 $p$ | 接收比特熵 $H(Y)$ | 关于发送比特的互信息 $I(X;Y)$ |
|---|---|---|
| 0.01 | 1 bit | 约 0.919 bit |
| 0.25 | 1 bit | 约 0.189 bit |

这个二元对称信道中，$I(X;Y)=1-H_2(p)$，其中 $H_2(p)=-p\log_2p-(1-p)\log_2(1-p)$。接收熵相同，误码率却明显不同；互信息衡量接收结果保留了多少发送信息。给定信道模型与输入约束后，再对输入分布优化，得到可可靠传输信息率的上限，即信道容量。上述比特翻转例子用于说明信息量的区别，AWGN 的容量计算还需指定功率与带宽等条件。

## 从时间同步、空间配准到语义配对

| 对齐层次 | 需要确定的对应 | 怎样核对 |
|---|---|---|
| 时间同步 | 同一事件的采样时刻、延迟与窗口 | 时间偏移和事件起止误差 |
| 空间配准 | 不同视角或传感器下的坐标关系 | 对应点、重投影误差 |
| 语义对应 | 片段/区域与描述表达的事件或属性 | 配对标注、检索排名与错误描述 |

可迁移的思想是先规定对应单位、允许的变换和误差，再检查一致性；三种对应不能相互替代。同步且配准的画面仍可能配错描述；整段语义匹配也不保证短事件定位准确。信号例子继续阅读 [7.2](../../07_multimodal_llm/02_signal_language_alignment.md)，空间观测见[二维观测与三维重建](../../03_deep_learning_fast/extensions/vision_geometry_and_3d.md)。

上例的两类信号 X 与两类标签 Y 各自都均匀。完全配对时，知道 X 后 Y 的条件熵为 0、互信息为 1 bit；独立打乱后，边缘分布不变，条件熵为 1、互信息为 0。它说明配对关系影响依赖量，不表示真实多模态互信息已被测出。

图文对比目标与候选归一化见 [7.1](../../07_multimodal_llm/01_vision_language.md)，一图多描述见[一图多描述的对齐训练](../../07_multimodal_llm/extensions/multimodal_training_details.md)。检索指标是本教程直接检查的量；互信息解释需要额外分布、采样和估计条件，不将对比损失直接当作互信息数值。

## 三种压缩分别减少什么，保留什么

| 压缩对象 | 减少的量 | 保留或核对的对象 |
|---|---|---|
| 数据的无损编码 | 描述数据所需比特 | 解码后逐字节恢复；计入模型及编码开销 |
| 任务表示 | 维度、时间分箱或输入 token | 事件、局部细节与任务指标；重建误差未必等于任务误差 |
| 模型状态 | 权重位宽、参数或缓存载荷 | 固定输入下的输出、质量和实际运行资源 |

PCA、时间分箱与量化都可减少某类载荷，但不保证保留任务证据。信息瓶颈提供保留任务相关信息、减少输入冗余的建模视角；普通训练并不自动精确求解相应互信息目标。表示压缩接回 [8.6](../../08_llm_engineering/06_edge_multimodal_deployment.md)，模型量化接回 [8.3](../../08_llm_engineering/01_quantization_distillation.md)。

“压缩即智能”适合作为讨论问题。[Hutter Prize](https://www.hutter1.net/prize/)以文本无损压缩鼓励建模研究，并把压缩器和压缩数据的大小共同计入目标。更准确预测统计结构可以降低理想编码代价；这并未把小模型、较小文件或较低 PPL 等同于理解、行动与可靠性。模型权重量化也不是该竞赛意义上的数据压缩。

连续变量若需讨论不确定性，应另用微分熵：

$$h(X) = -\int p(x) \log p(x) dx$$

微分熵依赖坐标和单位，可以为负；它不能直接作为离散文件的平均码长。工程压缩必须写出编码格式、精度或允许失真，以及实际字节和任务结果。

## 用一个算例判断能够支持的结论

保存概率表、计分单位与代码输出，回答：降低了什么代价？配对改变了什么？丢弃信息后哪个任务可能失败？从这些可检查的问题进入多模态与工程，而不是把所有压缩统一解释成能力提升。

**返回：** [第 5 章](../README.md)

<span id="_5-0-信息论基础"></span>
<span id="为什么需要理解信息论"></span>
<span id="信息熵"></span>
<span id="信息的定义"></span>
<span id="熵-entropy"></span>
<span id="离散熵的性质"></span>
<span id="例子"></span>
<span id="条件熵和联合熵"></span>
<span id="条件熵"></span>
<span id="联合熵"></span>
<span id="链式法则"></span>
<span id="交叉熵"></span>
<span id="定义"></span>
<span id="与熵的关系"></span>
<span id="在-llm-中的应用"></span>
<span id="kl-散度"></span>
<span id="定义-1"></span>
<span id="性质"></span>
<span id="直观理解"></span>
<span id="在-llm-中的应用-1"></span>
<span id="互信息"></span>
<span id="定义-2"></span>
<span id="与熵的关系-1"></span>
<span id="性质-1"></span>
<span id="在深度学习中的应用"></span>
<span id="困惑度"></span>
<span id="定义-3"></span>
<span id="直观理解-1"></span>
<span id="与交叉熵的关系"></span>
<span id="信息论中的不等式"></span>
<span id="jensen-不等式"></span>
<span id="gibbs-不等式"></span>
<span id="信息论在-llm-中的应用"></span>
<span id="_1-训练目标"></span>
<span id="_2-评估指标"></span>
<span id="_3-微调中的正则化"></span>
<span id="_4-对比学习"></span>
<span id="实践建议"></span>
<span id="监控训练"></span>
<span id="常见问题"></span>
<span id="信息论的直觉"></span>
<span id="与后续章节的连接"></span>
<span id="进一步阅读"></span>
