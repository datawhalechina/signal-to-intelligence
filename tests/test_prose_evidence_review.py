"""Cross-check condensed teaching prose against preserved experimental records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/"docs"


def read(path):
    return (DOCS/path).read_text()


def test_interface_compatibility_lives_in_code_guide_not_teaching_body():
    body = read("08_llm_engineering/02_inference_optimization.md")
    guide = read("appendix/C_code_guide.md")
    assert "C_code_guide.md#kv-cache-units" in body
    assert "MiB（1024² 字节）" in body
    assert "estimate_kv_cache_mb" not in body
    assert "{#kv-cache-units}" in guide
    for name in ("estimate_kv_cache_mib", "kv_cache_mib",
                 "estimate_kv_cache_mb", "kv_cache_mb"):
        assert name in guide
    assert "兼容别名" in guide


def test_prompt_and_lora_numbers_remain_in_teaching_body():
    project = ROOT/"projects/prompt_comparison"
    prompt = json.loads((project/"reference_results.json").read_text())["metrics"]
    prose = read("06_llm_applications/01_prompt_engineering.md")
    for name in ("zero_shot", "few_shot"):
        score = prompt[name]["test"]
        assert f'{score["correct"]}/{score["total"]}' in prose
        assert f'{score["format_pass"]}/{score["total"]}' in prose
    lora = json.loads((project/"lora_results.json").read_text())
    before, after = lora["metrics"]["before"], lora["metrics"]["after"]
    prose = read("05_llm_basics/04_finetuning.md")
    assert f'{before["correct"]}/{before["total"]}变为{after["correct"]}/{after["total"]}' in prose
    assert '测试任务效果却下降' in prose


def test_budget_teaching_tables_match_actual_positions_limits_and_units():
    report = json.loads((ROOT/"projects/image_text_retrieval/generation_budget_results.json").read_text())
    chapter7 = read("07_multimodal_llm/03_high_resolution.md")
    chapter8 = read("08_llm_engineering/06_edge_multimodal_deployment.md")
    eos = report["common"]["generation_config"]["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    for entry in report["conditions"]:
        positions = [d["counts"]["language_visual_positions"] for d in entry["diagnostics"]]
        cap = sum(len(d["token_ids"]) == 32 and d["token_ids"][-1] not in eos for d in entry["diagnostics"])
        assert f'| {entry["budget"]} | {min(positions)}—{max(positions)} | {cap}/10 |' in chapter7
        assert f'{entry["summary"]["median_seconds"]:.3f}' in chapter8
        memory = entry["memory"]["measured"]
        for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
            assert f'{memory[key]/1024**3:.3f}' in chapter8
    assert '新增token中位数，含结束标记' in chapter8
    assert 'CUDA已分配峰值（GiB）' in chapter8
    assert '04_applications.md#图像描述' in chapter7
    assert 'AUTOMATIC_CAPTION_CHECKS.md' in read('07_multimodal_llm/04_applications.md')


def test_projection_learning_and_interface_shapes_are_distinct():
    alignment = read("07_multimodal_llm/01_vision_language.md")
    assert '投影只解决接口与容量问题' not in alignment
    assert '配对目标的梯度可以更新投影参数' in alignment
    assert '只训练 8×8 投影矩阵' in alignment
    assert '固定参数推理' in alignment


def test_essential_scope_survives_prose_and_caption_compression():
    fourier = read("01_dsp/02_fourier.md")
    filters = read("01_dsp/03_filters.md")
    quantization = read("08_llm_engineering/01_quantization_distillation.md")
    grpo = read("05_llm_basics/05_rl_alignment.md")
    assert '不存在可直接套用的语言版 Nyquist 定理' in fourier
    assert '不能整体视为一个 LTI 滤波器' in filters
    assert '没有调用 INT8 计算内核' in quantization
    assert '目标函数算例' in grpo and '不执行模型采样或参数更新' in grpo
