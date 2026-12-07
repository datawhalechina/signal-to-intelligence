"""Check published result tables against saved, offline experiment evidence."""

import json
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PROJECTS = ROOT / "projects"


def read(page):
    return (DOCS / page).read_text(encoding="utf-8")


def result_table(text, key_column):
    """Read a simple result table, ignoring whitespace and Markdown alignment."""
    lines = iter(line.strip() for line in text.splitlines())

    def cells(line):
        return [cell.strip() for cell in line.strip("|").split("|")]

    for line in lines:
        if line.startswith("|") and cells(line)[0] == key_column:
            header = cells(line)
            assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells(next(lines)))
            rows = {}
            for line in lines:
                if not line.startswith("|"):
                    break
                key, *values = cells(line)
                assert key not in rows and len(values) == len(header) - 1, line
                rows[key] = values
            assert rows, key_column
            return header[1:], rows
    raise AssertionError(f"Result table not found: {key_column}")


def fraction(score, field):
    return f"{score[field]}/{score['total']}"


def test_prompt_result_rows_match_each_setting_and_dataset_split():
    report = json.loads((PROJECTS / "prompt_comparison/reference_results.json").read_text())
    headers, rows = result_table(read("06_llm_applications/01_prompt_engineering.md"), "提示设置")
    assert "开发集" in headers[0] and all("测试集" in header for header in headers[1:])
    assert "JSON" in headers[2]
    expected = {}
    for label, key in (("零样本", "zero_shot"), ("四条示例", "few_shot")):
        score = report["metrics"][key]
        expected[label] = [fraction(score["development"], "correct"),
                           fraction(score["test"], "correct"), fraction(score["test"], "format_pass")]
    assert rows == expected


def test_lora_result_rows_match_the_before_and_after_test_scores():
    report = json.loads((PROJECTS / "prompt_comparison/lora_results.json").read_text())
    headers, rows = result_table(read("05_llm_basics/06_evaluation.md"), "模型状态")
    assert "分类" in headers[0] and "格式" in headers[1]
    assert all("测试" in header for header in headers)
    assert rows == {
        label: [fraction(report["metrics"][key], field) for field in ("correct", "format_pass")]
        for label, key in (("微调前", "before"), ("微调后", "after"))
    }


def test_finetuning_lesson_identifies_saved_adapter_fields_and_evaluation():
    lesson = read("05_llm_basics/04_finetuning.md")
    report = json.loads((PROJECTS / "prompt_comparison/lora_results.json").read_text())
    for field in ("trained_parameter_change_norm_sum", "frozen_parameters_unchanged", "reload_tokens_equal"):
        assert field in report and f"`{field}`" in lesson, field
    assert "](06_evaluation.md#compare-lora-test-outputs)" in lesson


def test_budget_tables_match_each_budget_positions_token_cap_and_resources():
    report = json.loads((PROJECTS / "image_text_retrieval/generation_budget_results.json").read_text())
    position_headers, positions_by_budget = result_table(
        read("07_multimodal_llm/04_high_resolution.md"), "名义预算"
    )
    resource_headers, resources_by_budget = result_table(
        read("08_llm_engineering/06_edge_multimodal_deployment.md"), "名义预算"
    )
    limit = report["common"]["decode"]["max_new_tokens"]
    eos = report["common"]["generation_config"]["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]

    # Check technical labels, not the exact wording or punctuation of the headings.
    assert "视觉" in position_headers[0]
    assert re.search(rf"(?<!\d){limit}(?!\d)", position_headers[1])
    assert "上限" in position_headers[1] and "无结束标记" in position_headers[1]
    assert "中位" in resource_headers[0] and "秒" in resource_headers[0]
    assert all(term in resource_headers[1] for term in ("新增", "token", "中位", "含结束标记"))
    for header, metric in zip(resource_headers[2:], ("已分配", "保留"), strict=True):
        assert all(term in header for term in ("CUDA", metric, "峰值", "GiB"))

    budgets = {str(entry["budget"]) for entry in report["conditions"]}
    assert set(positions_by_budget) == set(resources_by_budget) == budgets
    for entry in report["conditions"]:
        budget = str(entry["budget"])
        diagnostics = entry["diagnostics"]
        positions = [row["counts"]["language_visual_positions"] for row in diagnostics]
        cap = sum(len(row["token_ids"]) == limit and row["token_ids"][-1] not in eos
                  for row in diagnostics)
        span, count = positions_by_budget[budget]
        assert tuple(map(int, re.split(r"\s*[-–—]\s*", span))) == (min(positions), max(positions)), budget
        assert count == f"{cap}/{len(diagnostics)}", budget

        seconds, tokens, allocated, reserved = map(float, resources_by_budget[budget])
        memory = entry["memory"]["measured"]
        assert seconds == round(entry["summary"]["median_seconds"], 3), budget
        assert tokens == median(len(call["token_ids"]) for call in entry["calls"]), budget
        assert allocated == round(memory["cuda_peak_allocated_bytes"] / 1024**3, 3), budget
        assert reserved == round(memory["cuda_peak_reserved_bytes"] / 1024**3, 3), budget


def test_kv_cache_unit_reference_documents_current_and_legacy_fields():
    assert "C_code_guide.md#kv-cache-units" in read("08_llm_engineering/02_inference_optimization.md")
    guide = read("appendix/C_code_guide.md").split('id="kv-cache-units"', 1)[1]
    section = re.split(r"\n#{1,6} ", guide, maxsplit=2)[1]
    assert "MiB" in section
    for name in ("estimate_kv_cache_mib", "kv_cache_mib", "estimate_kv_cache_mb", "kv_cache_mb"):
        assert f"`{name}`" in section
