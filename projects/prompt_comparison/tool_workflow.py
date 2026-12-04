"""Read-only synthetic order workflow and bounded rule-policy tool-loop checks."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from copy import deepcopy
import json
import math
import time

ORDERS = {'A': {'order_id': 'A', 'category': 'presale', 'delay_days': 6,
                'source_id': 'synthetic-order-A', 'queried_at': '2026-12-03T00:00:00Z'}}
POLICIES = {'presale': {'category': 'presale', 'minimum_delay_days': 5,
                       'source_id': 'synthetic-policy-presale', 'version': 'fixture-v1'}}


def get_order(order_id):
    if order_id not in ORDERS:
        raise LookupError('order_not_found')
    return deepcopy(ORDERS[order_id])


def search_policy(category):
    if category not in POLICIES:
        raise LookupError('policy_not_found')
    return deepcopy(POLICIES[category])


TOOLS = {'get_order': get_order, 'search_policy': search_policy}
FIELDS = {'get_order': 'order_id', 'search_policy': 'category'}


def validate(request, tools):
    if not isinstance(request, dict) or set(request) != {'tool', 'arguments'}:
        raise ValueError('request requires tool and arguments')
    name = request['tool']
    if not isinstance(name, str) or name not in FIELDS or name not in tools:
        raise ValueError('tool_not_allowed')
    params = request['arguments']
    field = FIELDS[name]
    if (not isinstance(params, dict) or set(params) != {field}
            or not isinstance(params[field], str) or not 1 <= len(params[field].strip()) <= 64):
        raise ValueError('invalid_arguments')
    return name, params


def run_loop(decide, *, tools=None, max_steps=4, max_calls=3, timeout_seconds=0.5):
    """Executor owns budget and stopping, not the simulated decision policy."""
    if (type(max_steps) is not int or max_steps < 1 or type(max_calls) is not int
            or max_calls < 1 or type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 10):
        raise ValueError('positive finite limits required')
    tools = TOOLS if tools is None else tools
    trace, observations, seen = [], [], set()
    start = time.monotonic()
    for step in range(max_steps):
        request = decide(deepcopy(observations))
        if isinstance(request, dict) and set(request) == {'answer'}:
            return {'status': 'completed', 'answer': request['answer'], 'trace': trace,
                    'elapsed_seconds': time.monotonic() - start}
        if len(trace) >= max_calls:
            return {'status': 'call_budget', 'answer': None, 'trace': trace}
        try:
            name, params = validate(request, tools)
        except ValueError as exc:
            return {'status': 'rejected', 'answer': None, 'trace': trace, 'error': str(exc)}
        signature = json.dumps([name, params], sort_keys=True)
        if signature in seen:
            return {'status': 'no_progress', 'answer': None, 'trace': trace}
        seen.add(signature)
        record = {'step': step + 1, 'tool': name, 'arguments': params, 'status': 'started'}
        trace.append(record)
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(tools[name], **params)
        try:
            result = future.result(timeout=timeout_seconds)
            if (not isinstance(result, dict) or not isinstance(result.get('source_id'), str)
                    or not result['source_id']):
                raise ValueError('tool_result_missing_source')
            if name == 'get_order':
                if (result.get('order_id') != params['order_id'] or not result.get('category')
                        or not isinstance(result.get('queried_at'), str)
                        or type(result.get('delay_days')) is not int or result['delay_days'] < 0):
                    raise ValueError('invalid_order_result')
            elif (result.get('category') != params['category'] or not result.get('version')
                  or type(result.get('minimum_delay_days')) is not int or result['minimum_delay_days'] < 0):
                raise ValueError('invalid_policy_result')
            record.update(status='ok', result=result)
            observations.append(result)
        except FutureTimeout:
            record['status'] = 'timeout'
            return {'status': 'tool_timeout', 'answer': None, 'trace': trace}
        except Exception as exc:
            record.update(status='failed', error=str(exc))
            return {'status': 'tool_failure', 'answer': None, 'trace': trace}
        finally:
            # A client deadline does not cancel a running operation. Only read-only
            # fixture tools are allowed; this is not an executor for write actions.
            pool.shutdown(wait=False, cancel_futures=True)
    return {'status': 'step_budget', 'answer': None, 'trace': trace}


def order_workflow(order_id, *, tools=None, **limits):
    """Fixed get_order -> search_policy sequence; no model or dynamic Agent needed."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {'status': 'needs_input', 'answer': None, 'trace': []}
    def decide(observations):
        if not observations:
            return {'tool': 'get_order', 'arguments': {'order_id': order_id}}
        if len(observations) == 1:
            return {'tool': 'search_policy', 'arguments': {'category': observations[0]['category']}}
        order, policy = observations
        if order['category'] != policy['category']:
            raise ValueError('source_category_mismatch')
        return {'answer': {'eligible': order['delay_days'] > policy['minimum_delay_days'],
                           'sources': [order['source_id'], policy['source_id']],
                           'policy_version': policy['version'], 'queried_at': order['queried_at'],
                           'action': 'report_only_no_application_submitted'}}
    return run_loop(decide, tools=tools, **limits)


def missing_policy(**_):
    raise LookupError('policy_not_found')


def timed_out_order(**_):
    raise TimeoutError('injected_read_timeout')


def main():
    cases = {'normal': order_workflow('A'), 'missing_id': order_workflow(''),
             'unknown_order': order_workflow('missing'),
             'missing_policy': order_workflow('A', tools={**TOOLS, 'search_policy': missing_policy}),
             'tool_timeout': order_workflow('A', tools={**TOOLS, 'get_order': timed_out_order}),
             'budget': order_workflow('A', max_calls=1)}
    print(json.dumps({'data_kind': 'synthetic_read_only_fixtures', 'cases': cases}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
