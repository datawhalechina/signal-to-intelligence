"""Check chapter prerequisites, training order and published repository links."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def read(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def test_multimodal_and_text_deployment_routes_have_distinct_prerequisites():
    paths = read("00_introduction/02_learning_plan.md")

    def route(goal):
        row = next(line for line in paths.splitlines()
                   if line.startswith("|") and goal in line.split("|")[1])
        entry = row.split("|")[2]
        return ["".join(parts) for parts in re.findall(r"第\s*(\d+)\s*章|(\b5\.1\b)", entry)]

    assert route("多模态") == ["3", "4", "5.1", "7"]
    assert route("部署") == ["6", "8"]


def test_chapter_two_sets_up_the_model_before_showing_the_gradient_update():
    section = read("02_optimization/01_gradient_descent.md")
    model = r"\hat y=wx+b"
    workflow = "](../public/diagrams/ch02-training-workflow.svg)"
    update = r"\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t)"
    assert section.index(model) < section.index(workflow) < section.index(update)


def test_repository_only_guides_are_linked_on_github_not_published_as_site_pages():
    config = read(".vitepress/config.mts")
    rewrite = next(line for line in config.splitlines() if "(notebooks|deploy)" in line)
    branch = config.split(rewrite, 1)[1].split("} else if", 1)[0]
    assert "attrSet('href'" in branch and "githubRepo" in branch and "/blob/main/" in branch
