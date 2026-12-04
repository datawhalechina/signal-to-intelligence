"""Execute selected topic examples without models or network access."""

from pathlib import Path
import re

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
CACHE = '05_llm_basics/extensions/inference_optimization.md'
SEARCH = '06_llm_applications/extensions/prompt_search.md'
DEPLOY = '08_llm_engineering/extensions/inference_deployment.md'


def run_example(relative, monkeypatch):
    monkeypatch.chdir(ROOT)
    path = DOCS / relative
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(encoding='utf-8'), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), 'exec'), scope)
    return scope


def test_cached_outputs_match_recomputation_and_history_edit_invalidates(monkeypatch):
    s = run_example(CACHE, monkeypatch)
    assert len(s['records']) == 6
    assert max(row['error'] for row in s['records']) < 1e-12
    assert s['stale_error'] > 1e-6
    np.testing.assert_allclose(s['keys'], s['positioned'](s['x']) @ s['wk'])
    np.testing.assert_allclose(s['values'], s['positioned'](s['x']) @ s['wv'])
    assert sum(row['step'] for row in s['records']) == 21


def test_changed_positions_or_weights_cannot_silently_reuse_old_cache(monkeypatch):
    s = run_example(CACHE, monkeypatch)
    q = (s['x'][-1:] + 0.1 * 5) @ s['wq']
    wrong = s['core'].scaled_dot_product_attention(q, s['x'] @ s['wk'], s['values'])[0]
    assert not np.allclose(wrong, s['reference'])
    s['wk'] = s['wk'] + 0.5
    assert not np.allclose(s['cached'], s['full_last'](s['x']))


def test_voting_fixture_counts_tasks_and_correlated_errors(monkeypatch):
    s = run_example(SEARCH, monkeypatch)
    assert s['single_correct'] == 1 and s['voted_correct'] == 3
    assert len(s['groups']) == 4
    assert sum(len(g['candidates']) for g in s['groups']) == 20
    assert s['results'][1]['selected'] == '8'
    assert s['results'][3]['invalid'] == 3
    assert s['vote'](['8'] * 5)['selected'] == '8'


def test_voting_handles_ties_invalid_and_normalized_answers(monkeypatch):
    s = run_example(SEARCH, monkeypatch)
    vote = s['vote']
    assert vote([])['selected'] is None
    assert vote(['bad', '?']) == {'selected': None, 'counts': {}, 'invalid': 2}
    assert vote(['1', '2'])['selected'] is None
    assert vote([' 03 ', '3', '4'])['selected'] == '3'
    assert vote([None, True, '123456789'])['invalid'] == 3
    source = (DOCS / SEARCH).read_text(encoding='utf-8')
    assert '选择函数不接收 gold' in source
    assert '弃权和超时都留在任务总数中' in source
    assert '未实现或实测思维树搜索' in source


def test_deployment_uses_existing_records_without_claiming_adoption():
    source = (DOCS / DEPLOY).read_text(encoding='utf-8')
    for term in ('workstation', 'WORKSTATION_INT8.md', 'CAPTION_REVIEW.md',
                 '生命周期峰值', '不从分母删除', '没有预设总体事实质量门槛', '没有合格输出时'):
        assert term in source
    assert '默认命令复算已保存报告，不加载模型或重跑计时' in source
    assert r'C_{\text{total}}=' not in source
    assert 'GPTQ、AWQ' not in source


def test_deployment_default_command_replays_audited_report(monkeypatch, capsys):
    import json
    from projects.prompt_comparison import workstation

    monkeypatch.setattr('sys.argv', ['workstation'])
    workstation.main()
    result = json.loads(capsys.readouterr().out)
    assert result['zero_shot']['unique_queries'] == 16
    assert result['few_shot']['calls'] == 48


def test_scoped_review_preserves_anchors_and_updates_inventory():
    anchors = {
        CACHE: ['prefill-与-decode', 'kv-cache', 'flash-attention', '长上下文', '权重量化', '最小性能记录'],
        SEARCH: ['self-consistency-自洽性', 'tree-of-thought-思维树', '用固定预算比较搜索是否值得'],
        DEPLOY: ['固定工作负载与高精度基线', '比较量化与推理后端',
                 '增加负载后同时比较吞吐与排队延迟', '用同一流量估算-api-与自部署费用'],
    }
    inventory = (DOCS / 'appendix/topic_review_inventory.md').read_text(encoding='utf-8')
    for relative, ids in anchors.items():
        text = (DOCS / relative).read_text(encoding='utf-8')
        for anchor in ids:
            assert f'id="{anchor}"' in text or '{#' + anchor + '}' in text
        row = next(line for line in inventory.splitlines() if f'../{relative})' in line)
        assert '| 专项已复核 |' in row
        assert 'test_inference_search_deployment_topics.py' in row
