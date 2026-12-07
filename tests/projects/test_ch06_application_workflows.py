from copy import deepcopy
import json
import time

import pytest

from projects.prompt_comparison.main import DEFAULT_REPORT, DATA_SHA256, evaluate, messages, parse_output, replay
from projects.prompt_comparison.tool_workflow import TOOLS, order_workflow, run_loop


def reference():
    return json.loads(DEFAULT_REPORT.read_text())


def test_saved_real_outputs_replay_and_keep_regression_cases():
    report = reference()
    metrics = replay(report)
    assert metrics == report['metrics']
    assert metrics['zero_shot']['test']['correct'] == 13
    assert metrics['few_shot']['test']['correct'] == 11
    assert report['schema_constrained']['status'] == 'not_run'
    assert report['protocol']['source_sha256'] == DATA_SHA256
    assert all(metrics[m]['test']['format_pass'] == 16 for m in metrics)
    assert all(r['messages'][-1]['content'] == item['content']
               for m in report['outputs'] for split in ('development', 'test')
               for r, item in zip(report['outputs'][m][split], report['protocol']['records'][split]))


@pytest.mark.parametrize('raw', ['```json\n{"label":"alert"}\n```', '{"label":"alert","extra":1}',
                               '{"label":"alert","label":"normal"}', '{"label":true}',
                               '{"label":"unknown"}', 'alert', '[]', None])
def test_scoring_does_not_silently_repair_invalid_outputs(raw):
    assert parse_output(raw) is None


def test_failures_stay_in_denominator():
    result = evaluate([{'id':'1', 'raw_output':'{"label":"normal"}', 'expected':'normal', 'status':'ok'},
                       {'id':'2', 'raw_output':'bad', 'expected':'alert', 'status':'ok'},
                       {'id':'3', 'raw_output':'timeout', 'expected':'alert', 'status':'execution_error'}])
    assert result['accuracy'] == 1/3
    assert result['format_pass_rate'] == 1/3
    assert result['execution_errors'] == result['invalid_output'] == 1


@pytest.mark.parametrize('change', ['missing_output', 'prompt', 'overlap'])
def test_replay_rejects_protocol_mismatches(change):
    report = reference()
    if change == 'missing_output': report['outputs']['zero_shot']['test'].pop()
    if change == 'prompt': report['outputs']['few_shot']['test'][0]['messages'][-1]['content'] = 'changed'
    if change == 'overlap': report['protocol']['records']['test'][0]['group_id'] = report['protocol']['records']['examples'][0]['group_id']
    with pytest.raises(ValueError): replay(report)


def test_examples_are_the_only_prompt_difference():
    p = reference()['protocol']['records']
    zero = messages(p['test'][0], [])
    few = messages(p['test'][0], p['examples'])
    assert zero[0] == few[0] and zero[-1] == few[-1]
    assert len(few) - len(zero) == 8


def test_order_workflow_is_read_only_and_preserves_sources():
    result = order_workflow('A')
    assert result['status'] == 'completed'
    assert result['answer']['eligible'] is True
    assert len(result['answer']['sources']) == 2
    assert result['answer']['action'] == 'report_only_no_application_submitted'
    assert [x['tool'] for x in result['trace']] == ['get_order', 'search_policy']
    assert order_workflow('')['status'] == 'needs_input'
    assert order_workflow('missing')['status'] == 'tool_failure'
    assert order_workflow('A', max_calls=1)['status'] == 'call_budget'
    assert order_workflow('A', max_steps=1)['status'] == 'step_budget'


@pytest.mark.parametrize(('delay_days', 'eligible'), [(5, False), (6, True)])
def test_order_delay_must_exceed_policy_threshold(delay_days, eligible):
    def order_at_delay(**kwargs):
        return {**TOOLS['get_order'](**kwargs), 'delay_days': delay_days}

    result = order_workflow('A', tools={**TOOLS, 'get_order': order_at_delay})
    assert result['status'] == 'completed'
    assert result['answer']['eligible'] is eligible


@pytest.mark.parametrize('tool_request', [{'tool':'send_email','arguments':{}},
                                     {'tool':'get_order','arguments':{'order_id':1}},
                                     {'tool':'get_order','arguments':{'order_id':'A','extra':1}}])
def test_bad_calls_are_rejected_before_execution(tool_request):
    calls = []
    result = run_loop(lambda _: tool_request, tools={'get_order': lambda **kw: calls.append(kw)})
    assert result['status'] == 'rejected' and not calls


def test_repeat_calls_stop_without_executing_again():
    result = run_loop(lambda _: {'tool':'get_order','arguments':{'order_id':'A'}})
    assert result['status'] == 'no_progress'
    assert len(result['trace']) == 1


def test_real_wait_timeout_is_not_reported_as_success():
    def slow_order(**_):
        time.sleep(.05)
        return {'source_id':'late-read-only-result'}
    result = order_workflow('A', tools={**TOOLS, 'get_order':slow_order}, timeout_seconds=.005)
    assert result['status'] == 'tool_timeout' and result['answer'] is None


def test_missing_policy_retains_successful_order_record():
    def missing(**_): raise LookupError('missing_policy')
    result = order_workflow('A', tools={**TOOLS, 'search_policy':missing})
    assert result['status'] == 'tool_failure'
    assert result['trace'][0]['status'] == 'ok'
    assert result['trace'][1]['status'] == 'failed'


def test_tool_result_cannot_silently_substitute_another_order():
    result = order_workflow('A', tools={**TOOLS, 'get_order': lambda **_: {
        'order_id': 'B', 'source_id': 'wrong-order', 'category': 'presale',
        'delay_days': 6, 'queried_at': '2026-12-03'}})
    assert result['status'] == 'tool_failure'
    assert result['answer'] is None
