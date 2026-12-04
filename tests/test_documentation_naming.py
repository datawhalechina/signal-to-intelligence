"""Keep learner-facing labels specific without breaking published anchors."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_document_titles_and_navigation_do_not_use_degree_labels():
    vague = re.compile(r"高级|进阶|框架深度|深度解析|深度剖析|深入理解|\badvanced\b", re.IGNORECASE)
    paths = [ROOT / "README.md", ROOT / "notebooks/README.md", *DOCS.rglob("*.md"),
             *ROOT.glob("projects/**/README.md")]
    violations = []
    for path in paths:
        if any(part in {"dist", "cache", "outputs"} for part in path.parts):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                # A renamed heading may keep its old fragment for compatibility.
                visible = re.sub(r"\s*\{#[^}]+\}", "", line)
                if vague.search(visible):
                    violations.append(f"{path.relative_to(ROOT)}: {visible}")
            elif line.startswith("**难度：**") and vague.search(line):
                violations.append(f"{path.relative_to(ROOT)}: {line}")
    config = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")
    for label in re.findall(r"text:\s*'([^']+)'", config):
        if vague.search(label):
            violations.append(f"navigation: {label}")
    assert violations == []


def test_renamed_optional_tasks_keep_completion_scope_and_old_fragments():
    chapter = (DOCS / "07_multimodal_llm/README.md").read_text()
    assert "### 可选训练：用配对数据训练小投影器" in chapter
    assert "{#进阶-用配对数据训练小投影器}" in chapter
    assert "不计入音频路径的最低完成条件" in chapter
    prompt = (DOCS / "06_llm_applications/01_prompt_engineering.md").read_text()
    assert "## 多次采样、分支搜索与提示优化 {#进阶阅读}" in prompt
    edge = (DOCS / "08_llm_engineering/06_edge_multimodal_deployment.md").read_text()
    assert "{#进阶任务-把表示压缩与模型精度一起验收}" in edge
    assert "此任务不属于上面的最低实践" in edge


def test_mathematical_order_terms_are_not_replaced_as_difficulty_labels():
    random_signals = (DOCS / "01_dsp/05_random_signals.md").read_text()
    theory = (DOCS / "03_deep_learning_fast/extensions/deep_learning_theory.md").read_text()
    assert "高阶矩" in random_signals
    assert "高阶多项式" in theory
