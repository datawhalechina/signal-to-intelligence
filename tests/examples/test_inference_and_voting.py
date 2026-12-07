"""Check the cache and voting examples without loading models."""

from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
CACHE = '05_llm_basics/extensions/inference_optimization.md'
SEARCH = '06_llm_applications/extensions/prompt_search.md'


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
