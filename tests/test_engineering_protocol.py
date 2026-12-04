from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('field,value', [('batch_size', True), ('batch_size', 1.5),
    ('prompt_tokens', -1), ('output_tokens', 0), ('prefill_ms_per_token', -1),
    ('prefill_ms_per_token', float('nan')), ('decode_ms_per_token', float('inf')),
    ('bytes_per_value', 0), ('batch_efficiency', 0), ('batch_efficiency', 1.1),
    ('kv_heads', 3)])
def test_invalid_inference_parameters_are_rejected(load_code_module, field, value):
    module = load_code_module('code/ch08_llm_engineering/inference_benchmark.py')
    config = module.InferenceConfig('bad', 1, 512, 128)
    setattr(config, field, value)
    with pytest.raises(ValueError): module.simulate_inference(config)


def test_kv_units_match_hand_calculation_and_old_api(load_code_module):
    module = load_code_module('code/ch08_llm_engineering/inference_benchmark.py')
    config = module.InferenceConfig('fixed', 1, 512, 128)
    result = module.simulate_inference(config)
    assert result.kv_cache_mib == result.kv_cache_mb == 320
    assert module.estimate_kv_cache_mib(config) == module.estimate_kv_cache_mb(config)
    assert all('continuous' not in row.name for row in module.compare_serving_modes())


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf'), True])
def test_invalid_prices_are_rejected(load_code_module, value):
    module = load_code_module('code/ch08_llm_engineering/cost_calculator.py')
    with pytest.raises(ValueError):
        module.estimate_single_model_cost(module.PriceCard('bad', value, 1), module.TrafficProfile(1, 10, 10))


def test_routing_does_not_truncate_invalid_request_counts(load_code_module):
    module = load_code_module('code/ch08_llm_engineering/cost_calculator.py')
    with pytest.raises(ValueError): module.estimate_routing_cost(module.TrafficProfile(1.5, 10, 10), .5)


def test_shared_evaluation_rules_and_production_composition():
    topic = (ROOT/'docs/05_llm_basics/extensions/evaluation_survey.md').read_text()
    for term in ('示例池', '开发集', '回归集', '最终测试集'): assert term in topic
    evaluation = (ROOT/'docs/08_llm_engineering/04_evaluation_benchmark.md').read_text()
    assert '../05_llm_basics/extensions/evaluation_survey.md#数据污染与切分' in evaluation
    assert '未参与修改的最终测试集' in evaluation
    production = (ROOT/'docs/08_llm_engineering/05_production_system.md').read_text()
    assert '应用编排：可组合提示、资料检索与工具流程' in production
    assert '任务路由\n  ├─ Prompt' not in production


def test_ch05_ch08_images_resolve_in_markdown():
    for chapter in ('05_llm_basics', '08_llm_engineering'):
        import re
        for path in (ROOT/'docs'/chapter).rglob('*.md'):
            for link in re.findall(r'!\[[^]]*\]\(([^)]+)\)', path.read_text()):
                assert not link.startswith('/'), (path, link)
                assert (path.parent/link).is_file(), (path, link)
