"""The engineering chapter has one numbered route and preserves published paths."""
from pathlib import Path
import math
import re

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = ROOT / "docs/08_llm_engineering"
ROUTE = (
    "04_evaluation_benchmark", "02_inference_optimization",
    "01_quantization_distillation", "03_cost_optimization",
    "05_production_system", "06_edge_multimodal_deployment",
)


def test_numbered_route_matches_home_sidebar_and_next_links():
    home = (CHAPTER / "README.md").read_text(encoding="utf-8")
    config = (ROOT / "docs/.vitepress/config.mts").read_text(encoding="utf-8")
    home_positions, sidebar_positions = [], []
    for number, stem in enumerate(ROUTE, 1):
        text = (CHAPTER / f"{stem}.md").read_text(encoding="utf-8")
        assert text.startswith(f"# 8.{number} ")
        home_positions.append(home.index(f"]({stem}.md)"))
        sidebar_positions.append(config.index(f"link: '/08_llm_engineering/{stem}'"))
        assert re.search(rf"\[8\.{number} [^\]]+\]\({stem}\.md\)", home)
        if number < len(ROUTE):
            following = text.split("**下一节：**")[-1]
            assert f"[8.{number + 1} " in following
            assert f"]({ROUTE[number]}.md)" in following
    assert home_positions == sorted(home_positions)
    assert sidebar_positions == sorted(sidebar_positions)


def test_old_title_fragments_remain_available():
    for stem, fragment in (
        (ROUTE[0], "_8-4-评估与基准"),
        (ROUTE[2], "_8-1-模型压缩-量化、剪枝与蒸馏"),
        (ROUTE[3], "_8-3-成本优化"),
        (ROUTE[5], "_8-6-端侧多模态-表示效率的联合验收"),
    ):
        text = (CHAPTER / f"{stem}.md").read_text(encoding="utf-8")
        assert f'id="{fragment}"' in text


def test_measurement_and_runtime_control_have_distinct_homes():
    baseline = (CHAPTER / f"{ROUTE[0]}.md").read_text(encoding="utf-8")
    production = (CHAPTER / f"{ROUTE[4]}.md").read_text(encoding="utf-8")
    assert "05_production_system.md#监控触发与版本恢复" in baseline
    assert "未参与修改的最终测试集" in baseline
    assert "线上失败案例 → 核对来源并归因" not in baseline
    assert "线上失败案例 → 核对来源并归因" in production
    assert "模型、适配器、Prompt、知识库、预处理与运行配置" in production
    assert "不能仅由服务日志自动得出" in production
    inference = (CHAPTER / f"{ROUTE[1]}.md").read_text(encoding="utf-8")
    compression = (CHAPTER / f"{ROUTE[2]}.md").read_text(encoding="utf-8")
    assert "固定维度滤波状态" in inference
    assert "输入采样误差改变观测，权重量化误差改变模型运算" in compression
    assert "教师也会出错" in compression


def test_cross_chapter_link_labels_match_the_new_section_numbers():
    numbers = {stem: n for n, stem in enumerate(ROUTE, 1)}
    for path in (ROOT / "docs").rglob("*.md"):
        if ".vitepress" in path.parts or path.name == "E_construction_history.md":
            continue
        for label, target in re.findall(r"\[([^\]\n]+)\]\(([^)\n]+)\)", path.read_text(encoding="utf-8")):
            stem = Path(target.split("#")[0]).stem
            number = re.search(r"8\.(\d)", label)
            if stem in numbers and number:
                assert int(number[1]) == numbers[stem], (path, label, target)


def test_distillation_example_matches_finite_difference_and_zero_kl(capsys):
    text = (CHAPTER / f"{ROUTE[2]}.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], "distillation_example", "exec"), scope)
    assert scope["kl"] > 0
    assert "CE=" in capsys.readouterr().out
    teacher, student = scope["teacher"], scope["student"]
    logits = [math.log(q) for q in student]

    def loss(z):
        partition = sum(math.exp(value) for value in z)
        return -sum(p * (value - math.log(partition)) for p, value in zip(teacher, z))

    for index, expected in enumerate(scope["logit_gradient"]):
        plus, minus = logits.copy(), logits.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numeric = (loss(plus) - loss(minus)) / 2e-6
        assert math.isclose(numeric, expected, abs_tol=1e-9)
    same = {}
    exec(blocks[0].replace("student = (0.4, 0.3, 0.3)", "student = teacher"), same)
    assert same["kl"] == 0
    assert same["logit_gradient"] == (0, 0, 0)


def test_multimodal_practice_keeps_quality_memory_and_adoption_separate():
    text = (CHAPTER / f"{ROUTE[5]}.md").read_text(encoding="utf-8")
    for field in ("任务与配置", "任务质量", "数据载荷", "运行内存", "耗时", "采用与回退"):
        assert f"| {field} |" in text
    assert "不跨任务按总分排序" in text
    assert "generation_budget" in text
    assert "不增加GPU运行要求" in text
    assert "格式通过或匹配分数较高，不自动填成事实正确" in text
