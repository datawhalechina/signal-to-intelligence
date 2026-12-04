"""Measured serial CPU generation and separate fixed-shape forward probes."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

from .main import DEFAULT_REPORT, MODEL_REVISION, digest, evaluate, messages

ROOT = Path(__file__).resolve().parent


def memory():
    fields = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('VmRSS', 'VmHWM'):
            number, unit = value.split()
            if unit != 'kB': raise ValueError('Expected Linux proc kB')
            fields[key + '_bytes'] = int(number) * 1024
    if len(fields) != 2: raise ValueError('Linux RSS fields required')
    return fields


def summary(rows):
    if not rows: raise ValueError('No measured requests')
    seconds = [r['seconds'] for r in rows]
    intervals = [r['tpot_seconds'] for r in rows if r['tpot_seconds'] is not None]
    return {'calls': len(rows), 'unique_queries': len({r['id'] for r in rows}), 'median_seconds': statistics.median(seconds),
            'median_ttft_seconds': statistics.median(r['ttft_seconds'] for r in rows),
            'median_tpot_seconds': statistics.median(intervals) if intervals else None,
            'input_tokens': sorted(set(r['input_tokens'] for r in rows)),
            'output_tokens': sorted(set(r['output_tokens'] for r in rows)),
            'quality': evaluate(rows)}


def run(model_path, repeats=3):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference = json.loads(DEFAULT_REPORT.read_text())
    report = {'data_kind': 'measured_serial_cpu', 'reference_sha256': digest(DEFAULT_REPORT),
              'model_revision': MODEL_REVISION, 'weights_sha256': digest(model_path/'model.safetensors'),
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                'transformers': transformers.__version__, 'device': 'cpu', 'dtype': 'float32',
                'threads': 2, 'platform': platform.platform()},
              'contract': {'repeats': repeats, 'warmup_per_mode': 2, 'do_sample': False,
                'max_new_tokens': 32, 'timing': 'generate only; excludes chat formatting and tokenization',
                'ttft': 'generate start to first new raw token delivered to streamer; no queue/network',
                'tpot': '(last-first raw token time)/(raw token count-1); null for <=1',
                'token_count': 'includes generated special tokens and EOS',
                'memory': 'process RSS; VmHWM is lifetime including load, not isolated request peak'},
              'memory_before_load': memory(), 'records': [], 'controlled_forward': []}
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32).eval()
    report['memory_after_load'] = memory()

    class Timer:
        def __init__(self): self.prompt = True; self.times = []
        def put(self, value):
            if self.prompt: self.prompt = False
            else: self.times.append(time.perf_counter())
        def end(self): pass

    data = reference['protocol']['records']
    for mode in ('zero_shot', 'few_shot'):
        examples = data['examples'] if mode == 'few_shot' else []
        prepared = []
        for item in data['test']:
            text = tokenizer.apply_chat_template(messages(item, examples), tokenize=False, add_generation_prompt=True)
            prepared.append((item, tokenizer(text, return_tensors='pt', add_special_tokens=False)))
        for _ in range(2):
            with torch.inference_mode(): model.generate(**prepared[0][1], max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for repetition in range(repeats):
            for item, inputs in prepared:
                timer = Timer(); start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, streamer=timer, max_new_tokens=32,
                                               do_sample=False, pad_token_id=tokenizer.eos_token_id)
                seconds = time.perf_counter() - start
                tokens = generated[0, inputs['input_ids'].shape[1]:].tolist()
                if len(timer.times) != len(tokens): raise ValueError('Streamer/raw-token count mismatch')
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                report['records'].append({'mode': mode, 'repeat': repetition, 'id': item['id'],
                    'expected': item['label'], 'raw_output': raw, 'status': 'ok',
                    'tokens': tokens, 'input_tokens': inputs['input_ids'].shape[1], 'output_tokens': len(tokens),
                    'seconds': seconds, 'ttft_seconds': timer.times[0] - start,
                    'tpot_seconds': (timer.times[-1]-timer.times[0])/(len(tokens)-1) if len(tokens)>1 else None})
        print('measured', mode, flush=True)
    report['memory_after_tasks'] = memory()
    report['summary'] = {m: summary([r for r in report['records'] if r['mode']==m]) for m in ('zero_shot','few_shot')}
    # Artificial repeated token IDs isolate shape and cache steps; not a language task.
    fixed = tokenizer.encode(' normal', add_special_tokens=False)[0]
    for length in (64, 256):
        for steps in (4, 16):
            measurements = []
            for repeat in range(2 + repeats):
                ids = torch.full((1, length), fixed, dtype=torch.long)
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model(input_ids=ids, use_cache=True)
                    prefill = time.perf_counter() - start
                    cache = output.past_key_values
                    decode_start = time.perf_counter()
                    for _ in range(steps-1):
                        output = model(input_ids=ids[:,:1], past_key_values=cache, use_cache=True)
                        cache = output.past_key_values
                    decode = time.perf_counter()-decode_start
                if repeat >= 2: measurements.append({'prefill_seconds': prefill, 'cached_decode_seconds':decode})
            report['controlled_forward'].append({'input_tokens': length, 'positions': steps,
                'fixed_token_id': fixed, 'quality': 'not_applicable_artificial_forward_probe', 'measurements': measurements})
    report['memory_after_forward_probes'] = memory()
    # Compare returned text to the frozen task reference, rather than infer quality from speed.
    original = {(m,r['id']):r['raw_output'] for m in reference['outputs'] for r in reference['outputs'][m]['test']}
    report['all_task_outputs_match_reference'] = all(r['raw_output']==original[r['mode'],r['id']] for r in report['records'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-model', action='store_true')
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--report', type=Path, default=ROOT/'workstation_results.json')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/workstation.json')
    args = parser.parse_args()
    if args.run_model:
        if args.model_path is None or args.model_path.name != MODEL_REVISION: parser.error('Use the pinned snapshot')
        if args.output.resolve() in (args.report.resolve(), DEFAULT_REPORT.resolve(), (ROOT/'workstation_results.json').resolve()):
            parser.error('Do not overwrite reference reports')
        report = run(args.model_path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    else:
        report = json.loads(args.report.read_text())
        if report['reference_sha256'] != digest(DEFAULT_REPORT): raise ValueError('Task reference changed')
        for mode in ('zero_shot','few_shot'):
            if summary([r for r in report['records'] if r['mode']==mode]) != report['summary'][mode]:
                raise ValueError('Saved summary differs from raw records')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
