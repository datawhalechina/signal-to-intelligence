"""Re-run the published offline caption checks and follow their evidence links."""
from pathlib import Path
import json
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def test_quality_protocol_replay_commands_produce_mechanical_signals(tmp_path):
    page = ROOT / 'projects/image_text_retrieval/CAPTION_QUALITY.md'
    blocks = re.findall(r'```bash\n(.*?)```', page.read_text(), re.DOTALL)
    replay, = (block for block in blocks if 'automatic_caption_checks' in block)
    commands = [shlex.split(line) for line in replay.replace('\\\n', ' ').splitlines()
                if line.strip() and not line.lstrip().startswith('#')]
    output = tmp_path / 'quality_checks'
    assert [args[:3] for args in commands] == [
        ['python', '-m', 'projects.image_text_retrieval.generation_budget'],
        ['python', '-m', 'projects.image_text_retrieval.automatic_caption_checks'],
    ]
    budget, checks = commands
    assert not budget[3:]
    assert len(checks) == 5 and checks[3] == '--output-dir'
    for args in (budget, [*checks[:4], str(output)]):
        subprocess.run([sys.executable, *args[1:]], cwd=ROOT, capture_output=True, text=True, check=True)
    report = json.loads((output / 'report.json').read_text())
    assert [item['cap_count'] for item in report['conditions']] == [4, 6, 6]
    assert report['factual_review_status'] == 'not_reviewed'
    assert 'clip' not in report


def test_chapter_caption_exercise_matches_the_offline_replay(tmp_path):
    lesson = (ROOT / "docs/07_multimodal_llm/05_applications.md").read_text(encoding="utf-8")
    module = "projects.image_text_retrieval.automatic_caption_checks"
    block, = (block for block in re.findall(r"```bash\n(.*?)```", lesson, re.DOTALL) if module in block)
    args = shlex.split(block.replace("\\\n", " "))
    assert args[:4] == ["python", "-m", module, "--output-dir"] and len(args) == 5
    output = tmp_path / "chapter-caption"
    subprocess.run(
        [sys.executable, *args[1:4], str(output)], cwd=ROOT, capture_output=True, text=True, check=True
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["factual_review_status"] == "not_reviewed"
    for condition in report["conditions"][:2]:
        row = next(row for row in condition["rows"] if row["image_id"] == 285)
        budget = condition["budget"]
        pattern = rf"(?m)^\|\s*{budget}\s*\|[^\n|]+\|\s*{row['output_tokens']}\s*\|"
        assert re.search(pattern + rf"\s*{'有' if row['ends_with_eos'] else '无'}\s*\|", lesson)


def test_quality_protocol_is_reachable_from_its_evidence_pages():
    project = ROOT / 'projects/image_text_retrieval'
    for filename in ('README.md', 'AUTOMATIC_CAPTION_CHECKS.md', 'GENERATION_BUDGET_RESULTS.md'):
        assert re.search(r'\]\(CAPTION_QUALITY\.md(?:#[^)]*)?\)', (project / filename).read_text())


def test_notebook_guide_routes_real_generation_to_its_script_protocol():
    guide = (ROOT/"docs/appendix/C_code_guide.md").read_text()
    notebooks = (ROOT/"notebooks/README.md").read_text()
    row = next(line for line in notebooks.splitlines() if line.startswith("| 7："))
    assert "](../docs/appendix/C_code_guide.md#qwen-generation-budget)" in row
    entry = guide.split('id="qwen-generation-budget"', 1)[1]
    assert "](../../projects/image_text_retrieval/GENERATION_BUDGET.md)" in entry
    protocol = (ROOT / "projects/image_text_retrieval/GENERATION_BUDGET.md").read_text()
    assert "python -m projects.image_text_retrieval.generation_budget" in protocol
    assert "](../../projects/image_text_retrieval/GENERATION_INTERFACE.md)" in entry
