"""Validate units, pricing inputs and simulation assumptions."""

import pytest


@pytest.mark.parametrize('field,value', [('batch_size', True), ('batch_size', 1.5),
    ('prompt_tokens', -1), ('output_tokens', 0), ('prefill_ms_per_token', -1),
    ('prefill_ms_per_token', float('nan')), ('decode_ms_per_token', float('inf')),
    ('bytes_per_value', 0), ('batch_efficiency', 0), ('batch_efficiency', 1.1),
    ('kv_heads', 3)])
def test_invalid_inference_parameters_are_rejected(load_code_module, field, value):
    module = load_code_module('code/ch08_llm_engineering/inference_benchmark.py')
    config = module.InferenceConfig('bad', 1, 512, 128)
    setattr(config, field, value)
    with pytest.raises(ValueError):
        module.simulate_inference(config)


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
    with pytest.raises(ValueError):
        module.estimate_routing_cost(module.TrafficProfile(1.5, 10, 10), .5)


def test_default_prices_are_explicit_teaching_assumptions(load_code_module):
    costs = load_code_module("code/ch08_llm_engineering/cost_calculator.py")
    assert costs.DEFAULT_PRICES and all(
        "teaching assumption" in card.source for card in costs.DEFAULT_PRICES.values()
    )


def test_engineering_default_catalog_labels_model_assumptions(load_code_module):
    module = load_code_module("code/ch08_llm_engineering/llm_engineering_demo.py")
    models = module.ModelSelector().models
    assert models and all(row.source.startswith("teaching assumption") for row in models.values())
