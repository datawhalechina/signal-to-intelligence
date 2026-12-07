# 选读：PPO、DPO 与 GRPO 的训练目标

**所属章节：** [第 5 章：LLM 基础](../README.md)
**前置阅读：** [5.5 后训练中的反馈与更新](../05_rl_alignment.md)

如果在读训练日志时分不清「旧策略」和「参考模型」，先查 [PPO 的概率比](#ppo-中的策略更新)与 [KL 正则](#kl-正则)：前者比较同一动作在当前和旧策略下的概率，后者检查策略偏移。如果想知道同组回答得到不同分数后怎样进入损失，直接看 [GRPO 的正负优势算例](#用正负优势核对裁剪方向)，手算一项概率比被裁剪后的值。手里只有偏好对时，查 [DPO 目标](#dpo-目标)怎样利用两条回答的相对概率。

---

## PPO 中的策略更新

在基于奖励模型的 RLHF 中，先固定本批采样策略的快照，称为旧策略，再生成回答并由奖励模型打分。更新时，当前策略在这些固定样本上重算概率；优势估计描述相对基线的收益。

PPO 常使用策略概率比：

$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)}
$$

要最大化的裁剪代理目标为：

$$
L^{clip}(\theta)=
\mathbb E_t\left[
\min\left(
r_t(\theta)A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right]
$$

使用最小化优化器时，对该代理目标取负号；价值损失、熵项与 KL 等按具体实现组合。裁剪限制单批数据对更新的推动范围，但不保证训练一定稳定。奖励尺度、优势估计、采样分布、价值函数和优化器仍会影响结果。

一个训练循环通常包含：

```text
固定旧策略快照并生成回答
  → 奖励模型与规则打分
  → 计算优势和 KL 统计
  → 更新策略与价值模型
  → 重新采样
```

## KL 正则

策略目标常加入相对参考模型的 KL 惩罚：

$$
J(\theta)=\mathbb E_{y\sim\pi_\theta(\cdot|x)}[r_\phi(x,y)]
-\beta D_{KL}(\pi_\theta(\cdot|x)\|\pi_{ref}(\cdot|x))
$$

$\beta$ 控制奖励优化与策略偏移之间的权衡。同时记录奖励、KL 与独立任务指标，分别判断分布变化与任务结果；输出正确性、安全性和偏好需要对应的测试与复核。

## DPO 目标

在 Bradley–Terry 偏好模型及带 KL 正则的奖励优化假设下，奖励差可写成策略与参考模型对数概率比的差。DPO 对偏好回答 $y_w$ 和非偏好回答 $y_l$ 使用：

$$
\mathcal L_{DPO}=-\mathbb E\left[
\log\sigma\left(
\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}
-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}
\right)
\right]
$$

该目标提高偏好回答相对于参考模型的概率优势。它省去单独的奖励模型和在线策略采样，但仍依赖以下假设与选择：

- 偏好对能代表目标行为；
- 参考模型与训练策略选择合理；
- $\beta$、样本长度和数据分布得到控制；
- 训练集偏好能迁移到未见提示。

## 基于可验证奖励的训练

数学题、代码测试或格式约束可以提供程序化奖励。对同一提示采样多个回答后，可用组内分数构造相对优势；GRPO 是采用这种思路的一类方法，并可省去独立价值模型。

程序化奖励描述反馈来源，GRPO 描述优化方法。奖励模型也能为 GRPO 提供评分；选方法前先检查验证器或奖励模型的输入、输出与错误。

可验证奖励只检查被编码进验证器的部分。例如单元测试通过不代表代码安全，最终答案正确也不代表中间解释可靠。

增加生成时计算有时能改善特定任务，但推理链更长不等于答案必然更准确。冗余步骤、早期错误传播和验证器漏洞都可能使更长输出变差。

## GRPO：组内优势与裁剪目标

沿用 [5.5 的组均值、总体标准差与相对优势](../05_rl_alignment.md#grpo)。这里只展开结果级奖励：同一提示 $x$ 的每条回答 $y_i$ 得到一个优势 $\hat A_i$，再应用到其生成位置。设回答长度为 $T_i$，令

$$
\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}
{\pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})},\qquad
u_{i,t}=\min\left(\rho_{i,t}\hat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\right).
$$

原始 GRPO 形式按回答内 token 平均，再按组平均，并可减去参考策略的 KL 项；实际实现需记录长度归一化与 KL 估计方法。固定本次组优势时，最大化这些代理项，最小化损失时取其负号。[DeepSeekMath §4.1](https://arxiv.org/html/2402.03300v2#S4.SS1)

三类策略分别保存：旧策略生成这批数据并给概率比分母；当前策略参与本次更新；参考策略用于约束偏移。当前策略更新若干次后是否重新采样，由训练配置决定，不能把旧策略永久当成当前策略。

### 用正负优势核对裁剪方向

取 $\epsilon=0.2$，下面直接核对 $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$：

| 概率比 $\rho$ | 优势 $A$ | 未裁剪项 | 裁剪项 | 取最小值 |
|---|---:|---:|---:|---:|
| 0.6 | +1 | 0.6 | 0.8 | 0.6 |
| 0.6 | −1 | −0.6 | −0.8 | −0.8 |
| 1.4 | +1 | 1.4 | 1.2 | 1.2 |
| 1.4 | −1 | −1.4 | −1.2 | −1.4 |

正负优势的饱和方向不同，不能只把概率比截断后乘优势。裁剪约束代理目标，不保证更新后的所有概率比都落在区间内。

### 零方差组没有相对奖励信号

固定 $G\ge2$，脚本采用 `std(ddof=0)` 与正的稳定常数 $\delta$。当奖励全部相同，中心化结果为零，相对优势为零；这与未执行训练、奖励缺失或调用失败不同。无效评分必须显式处理，不能自动改成零奖励。KL 或辅助目标仍可能提供梯度。

### 有限动作算例与真实语言训练分别记录

```bash
python code/ch05_llm_basics/grpo_math.py
```

这个固定算例把每个候选视为单 token 动作，手工设置旧、当前与参考概率，计算裁剪项。KL 按整个有限动作空间精确求和：

$$D_{KL}(p\|q)=\sum_a p(a)\log\frac{p(a)}{q(a)}.$$

因此它不是采样 token 的 KL 估计器，也不是多 token 轨迹训练。旧概率与参考概率在初始算例中数值相同，但函数分开接收它们；改变参考分布时，概率比保持不变，KL 会变化。用不同长度回答训练时，还需单独检查有效 token mask、长度归一化与终止位置。

**对照奖励和概率变化怎样影响 GRPO 目标。** 改变奖励、参考分布和概率比，分别保存优势、四种正负裁剪项与 KL；检验相同分布 KL 为零。默认程序不生成模型回答、不计算模型梯度、不更新参数；真实 GRPO 训练仍需另建采样、验证器、优化与独立测试链路。

### 固定概率，只改变奖励

在仓库根目录运行下面的 Python 代码。三组使用相同的新旧策略与参考分布，分别保留原始奖励、改变一项和让奖励全部相同：

```python
import numpy as np
from notebooks.bootstrap import load_code_module

demo = load_code_module("code/ch05_llm_basics/grpo_math.py")
old = np.full(4, 0.25)
current = np.array([0.30, 0.20, 0.30, 0.20])
reference = old.copy()
comparison = {}
for name, rewards in (("baseline", [1, 0, 1, 0]),
                      ("one_changed", [1, 1, 1, 0]),
                      ("all_equal", [1, 1, 1, 1])):
    advantages = demo.relative_advantages(rewards)
    objective = demo.surrogate(current, old, reference, np.arange(4), rewards)
    comparison[name] = {"advantages": advantages, "objective": objective}
    print(name, "advantages:", advantages, "objective:", objective)
print("sign_check:", demo.clipped_terms([0.6, 0.6, 1.4, 1.4], [1, -1, 1, -1]))
```

在 `all_equal` 里，四个优势都为零；当前策略与参考策略不同，目标仍有 KL 约束项。最后一行的四个裁剪结果可对照[上面的表](#用正负优势核对裁剪方向)：依次是 0.6、−0.8、1.2、−1.4。

## 实验记录

比较 SFT、DPO 或基于奖励的训练时，至少固定并记录：

```text
基础与参考模型版本
偏好数据来源及冲突率
回答长度分布
采样参数和随机种子
beta / KL 与奖励曲线
任务指标、人工胜率和置信区间
安全集与能力保持结果
```

只报告奖励上升或训练损失下降不足以证明对齐效果改善。

---

**返回：** [第 5 章：LLM 基础](../README.md)
