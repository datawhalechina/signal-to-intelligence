"""Check that the repository and site offer the same chapter practice and Quickstart."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_repository_title_matches_site_home_and_navigation_config():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    home = (ROOT / "docs/index.md").read_text(encoding="utf-8")
    config = (ROOT / "docs/.vitepress/config.mts").read_text(encoding="utf-8")
    title = re.search(r"(?m)^# (.+)$", readme)[1]
    assert re.search(r"(?m)^# (.+)$", home)[1] == title
    match = re.search(r"""(?m)^\s*title:\s*(['"])(.*?)\1,""", config)
    assert match is not None and match[2] == title


def section(text, heading):
    return re.split(r"^## ", text.split(f"## {heading}\n", 1)[1], maxsplit=1, flags=re.M)[0]


def chapter_routes(text):
    # Ignore introductory links, which may differ between GitHub and the site.
    links = re.findall(r"\]\((?:docs/|/)(0[1-8]_[^#\s]+)#([^\s)]+)\)", text)
    return [(page.removesuffix(".md").removesuffix("/README").rstrip("/"), anchor)
            for page, anchor in links]


def shell_commands(text):
    block = re.search(r"^```bash\n(.*?)^```", text, re.M | re.S)
    assert block is not None, "Quickstart is missing its Bash code block"
    return [line.strip() for line in block[1].splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def test_homepages_offer_a_direct_link_to_the_first_chapter_practice():
    readme = (ROOT / "README.md").read_text()
    site = (ROOT / "docs/index.md").read_text()
    first_practice = ("01_dsp", "最低实践任务")
    assert first_practice in chapter_routes(section(readme, "如何开始"))
    assert first_practice in chapter_routes(section(site, "从哪里开始"))


def test_homepages_share_an_experiment_command_and_leave_full_tests_out():
    readme = (ROOT / "README.md").read_text()
    site = (ROOT / "docs/index.md").read_text()
    root_run = section(readme, "本地运行与练习")
    site_run = section(site, "运行第一个实验")
    commands = shell_commands(root_run)
    assert shell_commands(site_run) == commands
    assert any(re.match(r"python\s+code/\S+\.py(?:\s|$)", line) for line in commands)
    for text in (root_run, site_run):
        assert not re.search(r"\bmake test(?![\w-])", text)
    assert site.index("## 运行第一个实验") < site.index("## 章节目录")


def test_repository_readme_embeds_one_accessible_theme_image():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The external license badge is not a teaching image.
    figures = re.findall(r"!\[([^\]]*)\]\((docs/public/diagrams/[^)]+)\)", readme)
    figures += [
        (image.get("alt", ""), image["src"])
        for tag in re.findall(r"<img\b[^>]*>", readme)
        if (image := dict(re.findall(r'\b(src|alt)="([^"]*)"', tag)))
        and image.get("src", "").startswith("docs/public/diagrams/")
    ]
    (alt, path), = figures
    assert alt.strip() and (ROOT / path).is_file()
