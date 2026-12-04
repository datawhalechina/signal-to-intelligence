"""Small offline module conversion tests; no model/data downloads or speed claims."""
import pytest

from projects.image_text_retrieval.workstation_benchmark import quantize_linear_layers, compare_reports


@pytest.fixture
def torch_runtime():
    torch = pytest.importorskip("torch")
    if "x86" not in torch.backends.quantized.supported_engines:
        pytest.skip("x86 dynamic quantization engine unavailable")
    previous = torch.backends.quantized.engine
    yield torch
    torch.backends.quantized.engine = previous


def test_dynamic_conversion_covers_linear_only(torch_runtime):
    torch = torch_runtime
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8),
                                    torch.nn.ReLU(), torch.nn.Linear(8, 4)).eval()
        x = torch.randn(3, 8)
        before = model(x)
        converted, record = quantize_linear_layers(model)
        assert converted is model
        assert record["module_count"] == 2
        assert record["module_names"] == ["0", "3"]
        assert converted[0].weight().dtype == torch.qint8
        assert converted[1].weight.dtype == torch.float32
        result = converted(x)
        assert result.shape == before.shape and torch.isfinite(result).all()
        # This verifies a benign fixture, not a universal model accuracy tolerance.
        torch.testing.assert_close(result, before, atol=0.05, rtol=0.05)


def test_unsupported_engine_and_no_linear_are_rejected(torch_runtime):
    torch = torch_runtime
    for engine in ("none", "not-an-engine"):
        with pytest.raises(ValueError, match="unavailable"):
            quantize_linear_layers(torch.nn.Sequential(torch.nn.Linear(2, 2)), engine)
    with pytest.raises(ValueError, match="no supported"):
        quantize_linear_layers(torch.nn.Sequential(torch.nn.LayerNorm(2)))


def test_non_float32_model_is_rejected(torch_runtime):
    torch = torch_runtime
    with pytest.raises(ValueError, match="CPU float32"):
        quantize_linear_layers(torch.nn.Sequential(torch.nn.Linear(2, 2)).double())


@pytest.fixture
def reports():
    from copy import deepcopy
    baseline = dict(manifest_sha256="m", reference_report_sha256="r", config={"repeats": 2},
        threads={"intraop": 2}, precision="float32",
        model=dict(model_id="fixture", revision="pinned", decode={}, image_processor_config={}),
        host=dict(cpu_model="fixture", platform="linux", process_affinity=[0]),
        records=[dict(repeat=i, image_id=1, condition="original", caption="one", token_ids=[1])
                 for i in range(2)])
    candidate = deepcopy(baseline)
    candidate["precision"] = "dynamic-int8"
    return baseline, candidate


def test_comparison_pairs_changes_and_detects_instability(reports):
    a, b = reports
    result = compare_reports(a, b)
    assert result["paired_calls"] == 2 and result["changed_inputs"] == 0
    b["records"][0]["caption"] = "changed"
    result = compare_reports(a, b)
    assert result["changed_inputs"] == 1
    assert not result["inputs"][0]["candidate_stable"]
    assert "not factual accuracy" in result["meaning"]


@pytest.mark.parametrize("field", ["manifest_sha256", "reference_report_sha256", "config", "threads"])
def test_protocol_mismatches_rejected(reports, field):
    a, b = reports
    b[field] = "different"
    with pytest.raises(ValueError, match="mismatch"):
        compare_reports(a, b)


def test_duplicate_or_missing_calls_rejected(reports):
    a, b = reports
    b["records"].pop()
    with pytest.raises(ValueError, match="identities"):
        compare_reports(a, b)
    b["records"] = [a["records"][0]] * 2
    with pytest.raises(ValueError, match="duplicate"):
        compare_reports(a, b)


def test_quantization_result_scope_is_explicit_and_routed():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name in ("projects/image_text_retrieval/README.md", "docs/08_llm_engineering/01_quantization_distillation.md",
                 "docs/appendix/C_code_guide.md"):
        assert "WORKSTATION_INT8.md" in (root / name).read_text()
    text = (root / "projects/image_text_retrieval/WORKSTATION_INT8.md").read_text()
    assert "17/20" in text and "不是全图 INT8" in text
    assert "尚未经独立人工复核" in text
    assert "没有保存量化模型文件" in text
    assert "保留 float32 为回退" in text
