"""Appendix entry points route to one owner without promising unmeasured resources."""
import ast
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
APPENDIX = ROOT / "docs/appendix"


def read(name):
    return (APPENDIX / name).read_text(encoding="utf-8")


def test_home_covers_guides_and_index_is_only_a_compatibility_entry():
    home = read("README.md")
    for path in APPENDIX.glob("*.md"):
        if path.name not in ("INDEX.md", "README.md"):
            assert f"]({path.name})" in home, path
    old = read("INDEX.md")
    assert "[附录首页](README.md)" in old
    assert not re.search(r"^## ", old, re.MULTILINE)
    assert 'id="🎯-快速决策树-选择你的路径"' in old
    for path in APPENDIX.glob("*.md"):
        if path.name not in ("INDEX.md", "E_construction_history.md"):
            assert "](INDEX.md)" not in path.read_text(encoding="utf-8")
    config = (ROOT / "docs/.vitepress/config.mts").read_text(encoding="utf-8")
    homes = config.split("const chapterHomeSources = [", 1)[1].split("]", 1)[0]
    assert "'appendix'" in homes
    assert "['appendix/INDEX.md', 'appendix/legacy-navigation.md']" in config
    assert not (ROOT / "docs/public/appendix/index.html").exists()


def test_cloud_scope_has_no_fixed_quota_or_unavailable_one_click_promise():
    text = read("B_cloud_deployment.md")
    for obsolete in ("4-6h/天", "30h/周", "无限", "免费 P100 GPU", "敬请期待", "your-key-here"):
        assert obsolete not in text
    assert "没有经过验证的一键项目入口" in text
    assert "不是" in text and "Cloud Native Buildpacks" in text
    assert "research.google.com/colaboratory/faq.html" in text
    assert "B_docker_cnb.md#本仓库容器运行" in text


def test_default_and_optional_dependencies_are_not_conflated():
    guide = read("C_code_guide.md")
    row = next(line for line in guide.splitlines() if line.startswith("| 第4章 Transformer |"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert "networkx" not in cells[1]
    assert "networkx" in cells[2]
    setup = read("B_environment_setup.md")
    assert "第 1-6 章全部" not in setup
    assert "可选依赖" in setup
    assert setup.index("cd signal-to-intelligence") < setup.index("conda create")
    api = read("B_api_configuration.md")
    assert "当前 `llm_api_demo.py` 读取进程环境变量" in api
    assert "python -m pip install python-dotenv" in api
    assert "runpy.run_path" in api


def test_download_commands_and_operating_commands_have_single_owners():
    local = read("B_local_inference.md")
    sources = read("B_model_sources.md")
    assert "hf download" not in local
    assert "huggingface-cli download" not in local
    assert "B_model_sources.md#hugging-face" in local
    assert "hf download ORG/REPO" in sources
    assert "--revision COMMIT_OR_TAG" in sources
    guide, rules = read("C_code_guide.md"), read("E_project_maintenance.md")
    assert "| `make run-exp-ch01` |" in guide
    assert "| `make run-exp-ch01` |" not in rules
    assert "C_code_guide.md#常用-make-命令" in rules
    assert "from dotenv import load_dotenv" not in guide
    assert "B_api_configuration.md#设置环境变量" in guide


def test_container_guide_matches_hardened_configuration():
    guide = read("B_docker_cnb.md")
    assert "不是云开发环境或 GPU 服务" in guide
    assert "共享宿主内核" in guide
    assert "随机 token 认证" in guide
    assert "127.0.0.1" in guide
    assert "make docker-check" in guide
    assert "配置解析通过不表示" in guide
    assert "../../deploy/Dockerfile" in guide
    for filename in ("docker-compose.yml", "docker-compose.gpu.yml"):
        config = (ROOT / "deploy" / filename).read_text(encoding="utf-8")
        assert "NotebookApp.token=''" not in config
        assert "127.0.0.1:" in config


def test_reorganized_guides_keep_legacy_fragments_unique():
    cases = {
        "INDEX.md": ("📚-完整文档列表", "💡-建议阅读顺序"),
        "B_cloud_deployment.md": ("google-colab-免费-推荐", "对比表"),
        "B_local_inference.md": ("ollama-最简单的本地推理", "显存需求速查"),
        "B_docker_cnb.md": ("docker-vs-cnb-对比", "llm-应用-docker-化实例", "云平台部署"),
    }
    for name, fragments in cases.items():
        text = read(name)
        for fragment in fragments:
            assert f'id="{fragment}"' in text or "{#" + fragment + "}" in text
        ids = re.findall(r'id="([^"]+)"|\{#([^}]+)\}', text)
        flattened = [left or right for left, right in ids]
        assert len(flattened) == len(set(flattened)), name


def test_changed_guide_examples_parse_without_running_network_or_services():
    for name in ("B_cloud_deployment.md", "B_local_inference.md", "B_docker_cnb.md", "B_api_configuration.md"):
        text = read(name)
        for language, block in re.findall(r"```(python|bash)\n(.*?)```", text, re.DOTALL):
            if language == "python":
                if any(line.startswith(("!", "%")) for line in block.splitlines()):
                    continue  # Notebook magics are not ordinary Python.
                ast.parse(block, filename=name)
            else:
                result = subprocess.run(["bash", "-n"], input=block, text=True, capture_output=True)
                assert result.returncode == 0, (name, result.stderr)
