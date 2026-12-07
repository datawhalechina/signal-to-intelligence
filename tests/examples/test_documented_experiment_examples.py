"""Run learner-facing comparisons without plotting, downloads or model inference."""
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'


def example(relative, marker):
    path = DOCS / relative
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    selected = [code for code in blocks if marker in code]
    assert len(selected) == 1
    scope = {}
    exec(compile(selected[0], str(path), 'exec'), scope)
    return scope


def test_reward_comparison_retains_reference_penalty_at_zero_advantage():
    page = (DOCS / '05_llm_basics/05_rl_alignment.md').read_text()
    assert 'extensions/alignment_details.md#固定概率-只改变奖励' in page
    scope = example('05_llm_basics/extensions/alignment_details.md', 'comparison = {}')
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


def test_agent_and_system_design_share_one_order_workflow_run():
    text = (DOCS / '06_llm_applications/04_agent.md').read_text()
    commands = re.findall(r'```bash\n(.*?)```', text, re.DOTALL)
    command = 'python -m projects.prompt_comparison.tool_workflow'
    output = 'data/generated/ch06/order_workflow.json'
    assert sum(block.count(f'{command} > {output}') for block in commands) == 1
    for name in ('README.md', '05_system_design.md'):
        document = (DOCS / '06_llm_applications' / name).read_text()
        assert command not in document
        assert '04_agent.md#实验-运行规则模拟的工具循环-查看调用记录' in document
    assert output in (DOCS / "06_llm_applications/05_system_design.md").read_text()
    replay = subprocess.run([sys.executable, '-m', 'projects.prompt_comparison.tool_workflow'],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    cases = json.loads(replay.stdout)['cases']
    assert [entry['tool'] for entry in cases['normal']['trace']] == ['get_order', 'search_policy']
    assert cases['normal']['answer']['sources'] == ['synthetic-order-A', 'synthetic-policy-presale']
    assert cases['missing_id']['trace'] == []
    assert cases['missing_policy']['answer'] is None
    assert cases['tool_timeout']['status'] == 'tool_timeout'
    from projects.prompt_comparison.tool_workflow import order_workflow
    assert order_workflow('A', max_calls=1)['status'] == 'call_budget'


def test_inference_comparison_counts_output_budget_and_actual_kv_heads():
    scope = example('08_llm_engineering/02_inference_optimization.md', 'configs = (baseline,')
    results = scope['results']
    assert [results[name].kv_cache_mib for name in ('baseline', 'longer_input', 'fewer_kv_heads')] == [320, 576, 80]
    assert results['longer_input'].kv_cache_mib / results['baseline'].kv_cache_mib == 1.8
    assert results['fewer_kv_heads'].prefill_ms == results['baseline'].prefill_ms
    assert all(result.data_kind == 'simulated_estimate' for result in results.values())
