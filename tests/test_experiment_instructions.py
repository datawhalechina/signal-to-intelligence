"""Run learner-facing comparisons without plotting, downloads or model inference."""
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


def example(relative, marker):
    path = DOCS / relative
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    selected = [code for code in blocks if marker in code]
    assert len(selected) == 1
    scope = {}
    exec(compile(selected[0], str(path), 'exec'), scope)
    return scope


def test_data_mixture_example_preserves_budget_and_original_scores():
    scope = example('05_llm_basics/02_training_data.md', 'budget = 1_000_000')
    baseline, candidate = scope['baseline'], scope['candidate']
    np.testing.assert_array_equal(baseline['token_shares'], [42, 18, 14, 11, 15])
    np.testing.assert_array_equal(candidate, [32, 18, 24, 11, 15])
    assert scope['token_counts'].sum() == scope['budget']
    assert (candidate[2] - baseline['token_shares'][2]) * scope['budget'] / 100 == 100_000
    np.testing.assert_array_equal(baseline['target_metric'], [61, 69, 66, 71])


def test_reward_comparison_retains_reference_penalty_at_zero_advantage():
    scope = example('05_llm_basics/05_rl_alignment.md', 'comparison = {}')
    equal = scope['comparison']['all_equal']
    np.testing.assert_array_equal(equal['advantages'], np.zeros(4))
    penalty = -0.05 * scope['demo'].exact_kl(scope['current'], scope['reference'])
    assert penalty < 0
    assert np.isclose(equal['objective'], penalty)
    np.testing.assert_allclose(scope['demo'].clipped_terms([.6, .6, 1.4, 1.4], [1, -1, 1, -1]),
                               [.6, -.8, 1.2, -1.4])
    assert scope['comparison']['baseline']['objective'] != scope['comparison']['one_changed']['objective']


def test_missing_rag_evidence_does_not_make_candidates_empty():
    scope = example('06_llm_applications/03_rag.md', 'rag.knowledge_base =')
    assert scope['before']['retrieved_docs'][0]['id'] == 1
    assert scope['after']['num_retrieved'] == 2
    assert all(doc['id'] != 1 for doc in scope['after']['retrieved_docs'])
    assert 'enhanced_prompt' in scope['after']
    assert 'answer' not in scope['after']


def test_workflow_command_is_a_real_markdown_fence_not_literal_newlines():
    text = (DOCS / '06_llm_applications/04_agent.md').read_text()
    commands = re.findall(r'```bash\n(.*?)```', text, re.DOTALL)
    assert any('python -m projects.prompt_comparison.tool_workflow' in block for block in commands)
    assert r'\n\n```bash' not in text
    from projects.prompt_comparison.tool_workflow import order_workflow
    assert order_workflow('A')['status'] == 'completed'
    assert order_workflow('A', max_calls=1)['status'] == 'call_budget'


def test_inference_comparison_counts_output_budget_and_actual_kv_heads():
    scope = example('08_llm_engineering/02_inference_optimization.md', 'configs = (baseline,')
    results = scope['results']
    assert [results[name].kv_cache_mib for name in ('baseline', 'longer_input', 'fewer_kv_heads')] == [320, 576, 80]
    assert results['longer_input'].kv_cache_mib / results['baseline'].kv_cache_mib == 1.8
    assert results['fewer_kv_heads'].prefill_ms == results['baseline'].prefill_ms
    assert all(result.data_kind == 'simulated_estimate' for result in results.values())
