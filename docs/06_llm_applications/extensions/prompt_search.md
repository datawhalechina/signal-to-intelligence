# 选读：何时增加候选采样与分支搜索

前置：[6.1 提示设计与固定样本比较](../01_prompt_engineering.md)。先有任务指标、单次调用基线和可检查的验证器，再考虑增加候选。

<a id="self-consistency-自洽性" name="self-consistency-自洽性"></a>

## 候选的一致性，与独立检查分别提供什么证据

信号处理中，多次观测能否改善估计取决于噪声相关性和合并规则。多次生成也可能共享同一种错误；重复次数本身不提供正确答案。

[Self-Consistency](https://arxiv.org/abs/2203.11171)采样多条推理路径，再聚合最终答案。这里用“规范化后频数最高”说明答案聚合；外部验证器按答案、测试或约束检查候选，是另一种选择依据，应分开记录。

| 选择依据 | 读取什么 | 保留哪些记录 |
|---|---|---|
| 答案频数 | 候选的规范化答案 | 候选总数、解析失败、频数与并列情况 |
| 外部验证器 | 候选及事先固定的任务约束 | 各项检查、缺失奖励、验证器错误与选择结果 |

候选生成、选择与最终评价是三步。最终测试真值只用于评价；若选择时就读取它，测得的是带答案的筛选，不是可部署的搜索。

## 实验：投票能修正个别错误，也能重复同一种错误

下面四组整数回答是人工构造的机制算例，不调用模型。每组的第一个候选作为单候选对照，五个候选参与投票；并列最高频或全部解析失败时弃权，仍保留在任务分母中。

```python
from collections import Counter
import re

def integer_answer(text):
    if not isinstance(text, str) or not re.fullmatch(r"-?\d{1,8}", text.strip()):
        return None
    return str(int(text.strip()))

def vote(candidates):
    parsed = [integer_answer(text) for text in candidates]
    counts = Counter(answer for answer in parsed if answer is not None)
    best = max(counts.values(), default=0)
    winners = [answer for answer, count in counts.items() if count == best]
    selected = winners[0] if len(winners) == 1 else None
    return {"selected": selected, "counts": dict(counts),
            "invalid": sum(answer is None for answer in parsed)}

groups = [
    {"id": "A", "gold": "4", "candidates": ["4", "4", "5", "4", "5"]},
    {"id": "B", "gold": "9", "candidates": ["8", "8", "9", "8", "9"]},
    {"id": "C", "gold": "6", "candidates": ["5", "6", "6", "6", "5"]},
    {"id": "D", "gold": "3", "candidates": ["bad", "3", "3", "bad", "?"]},
]
single_correct = voted_correct = 0
results = []
for group in groups:
    result = vote(group["candidates"])  # 选择函数不接收 gold。
    single_correct += integer_answer(group["candidates"][0]) == group["gold"]
    voted_correct += result["selected"] == group["gold"]
    results.append({"id": group["id"], **result})
print("单候选／投票正确数", single_correct, voted_correct, "分母", len(groups))
print("候选预算", len(groups), sum(len(g["candidates"]) for g in groups))
print(results)
assert (single_correct, voted_correct) == (1, 3)
assert results[1]["selected"] == "8"  # 一致但错误。
```

本例单候选和投票正确数为 1/4、3/4，候选预算为 4、20；这是构造数据上的规则结果，不是模型成绩。若假设一次调用生成一个候选且每次成本相同，预算／正确任务数分别为 4 和约 6.67。质量和单位成功预算应一起看，实际费用还需使用真实输入输出 token、重试、验证和等待记录。

**对照一致的错误和票数并列。** 把 B 的五个候选都改为 `8`，再把 C 改为最高频并列；记录错误一致性、弃权数及四个任务的总分母。解析成功只说明满足此处的整数格式，正确性仍由独立真值检查。函数限定最多八位整数，仅服务本练习，不是通用数学答案解析器。

<a id="tree-of-thought-思维树" name="tree-of-thought-思维树"></a>

## 分支搜索怎样决定扩展、剪枝与停止

[Tree of Thoughts](https://arxiv.org/abs/2305.10601)进一步组织中间思路的探索。相较于生成完整回答后投票，它需要给中间状态评分，并决定扩展哪一支、保留多少候选、何时回溯和停止。

迁移第 2 章序贯决策的思路时，先写出当前可见状态、可选动作、终止条件和预算；模型给出的分数只是启发式评价，不保证选出最优路径。保留每次扩展与剪枝的依据，核查是否误删了有效分支。这里介绍组织方式，未实现或实测思维树搜索。

<a id="用固定预算比较搜索是否值得" name="用固定预算比较搜索是否值得"></a>

## 先在开发任务选预算，再冻结最终测试

1. 沿用 [6.1](../01_prompt_engineering.md)的示例、开发与最终测试分工。在开发任务选择候选数、并列处理、验证器和停止规则，记录总预算。
2. 冻结模型、提示、解码和选择规则后运行最终测试。逐条保存全部候选、无效输出、选择依据与结果，弃权和超时都留在任务总数中。
3. 同时报单次任务正确率、候选／调用数、token、端到端时延及成功任务成本。若采用提前停止，保留实际预算，不能用上限代替实际调用数。

程序化提示优化也遵守相同划分，不使用最终测试答案反复生成和筛选提示。增加候选是推理阶段的资源分配，不更新参数；奖励驱动的参数训练见 [5.5](../../05_llm_basics/05_rl_alignment.md)，运行测量见 [8.1](../../08_llm_engineering/04_evaluation_benchmark.md)。

返回 [6.1](../01_prompt_engineering.md)。
