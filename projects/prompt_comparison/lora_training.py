"""Small, explicit q/v LoRA training; default reads a saved real-run report."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform

from .main import DEFAULT_REPORT, MODEL_REVISION, digest, evaluate, messages

ROOT = Path(__file__).resolve().parent


def attach_lora(model, rank=4, alpha=4):
    """Teaching implementation, not a PEFT checkpoint format."""
    import torch
    from torch import nn
    if type(rank) is not int or rank < 1 or alpha <= 0: raise ValueError('Positive rank/alpha required')
    for parameter in model.parameters(): parameter.requires_grad_(False)
    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device))
            nn.init.normal_(self.lora_A, std=.02)
        def forward(self, value):
            return self.base(value) + (value @ self.lora_A.T @ self.lora_B.T) * (alpha/rank)
    names = []
    for name, module in list(model.named_modules()):
        if name.split('.')[-1] in ('q_proj','v_proj') and isinstance(module, nn.Linear):
            parent_name, _, leaf = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, LoRALinear(module))
            names.append(name)
    if not names: raise ValueError('No q_proj/v_proj Linear modules found')
    return names


def adapter_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def restore_adapter(model, state):
    import torch
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(params) != set(state): raise ValueError('Adapter names differ')
    with torch.no_grad():
        for name, parameter in params.items():
            if parameter.shape != state[name].shape: raise ValueError('Adapter shape differs')
            parameter.copy_(state[name])


def frozen_hash(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            value.update(name.encode())
            value.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def run(model_path, output_dir):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference = json.loads(DEFAULT_REPORT.read_text())
    records = reference['protocol']['records']
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    def load():
        return AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32).eval()
    def batch(item):
        prefix = tokenizer.apply_chat_template(messages(item, []), tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
        answer_ids = tokenizer.encode(json.dumps({'label':item['label']}), add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = prompt_ids + answer_ids
        if len(ids)>256: raise ValueError('Training answer would exceed the fixed token budget')
        return {'input_ids':torch.tensor([ids]), 'labels':torch.tensor([[-100]*len(prompt_ids)+answer_ids])}, len(answer_ids)
    train = [batch(r) for r in records['examples']]
    validation = [batch(r) for r in records['development']]
    def loss_on(model, samples):
        with torch.no_grad():
            return sum(float(model(**b).loss)*n for b,n in samples)/sum(n for _,n in samples)
    def predict(model, samples):
        output = []
        for item in samples:
            text = tokenizer.apply_chat_template(messages(item, []), tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            new = ids[0,inputs['input_ids'].shape[1]:].tolist()
            output.append({'id':item['id'], 'expected':item['label'], 'raw_output':tokenizer.decode(new,skip_special_tokens=True),
                           'tokens':new, 'status':'ok'})
        return output
    model = load()
    probe = train[0][0]['input_ids']
    with torch.inference_mode(): base_logits = model(input_ids=probe).logits[:,-1].clone()
    names = attach_lora(model)
    with torch.inference_mode(): initial_logits = model(input_ids=probe).logits[:,-1]
    if not torch.equal(base_logits, initial_logits): raise ValueError('Zero B changed the initial model')
    frozen_before = frozen_hash(model)
    before = predict(model, records['test'])
    initial_state = adapter_state(model)
    initial_loss = loss_on(model, validation)
    best_loss, selected, selected_step = initial_loss, initial_state, 0
    history = [{'step':0, 'validation_loss':initial_loss, 'train_loss':loss_on(model,train)}]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=0)
    first_gradient = None
    for step in range(1,13):
        optimizer.zero_grad(set_to_none=True)
        denominator = sum(n for _,n in train)
        for inputs,n in train:
            (model(**inputs).loss * n/denominator).backward()
        if first_gradient is None:
            first_gradient = {kind:sum(float(p.grad.norm()) for name,p in model.named_parameters()
                                      if name.endswith(kind) and p.grad is not None) for kind in ('lora_A','lora_B')}
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise ValueError('Frozen parameter received gradient')
        optimizer.step()
        if step % 4 == 0:
            current = loss_on(model,validation)
            history.append({'step':step, 'validation_loss':current, 'train_loss':loss_on(model,train)})
            if current < best_loss:
                best_loss, selected, selected_step = current, adapter_state(model), step
            print('step',step,'validation',current,flush=True)
    final_state = adapter_state(model)
    trained_change = sum(float((final_state[n]-initial_state[n]).norm()) for n in final_state)
    if frozen_hash(model) != frozen_before: raise ValueError('Frozen weights changed')
    restore_adapter(model,selected)
    after = predict(model,records['test'])
    output_dir.mkdir(parents=True,exist_ok=True)
    path = output_dir/'adapter.pt'
    torch.save(selected,path)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model, optimizer
    gc.collect()
    model = load()
    attach_lora(model)
    restore_adapter(model, torch.load(path, map_location='cpu', weights_only=True))
    reloaded = predict(model,records['test'])
    same = [x['tokens'] for x in after] == [x['tokens'] for x in reloaded]
    if not same: raise ValueError('Reloaded generation differs')
    report = {'data_kind':'real_lora_training', 'task_reference_sha256':digest(DEFAULT_REPORT),
        'model_revision':MODEL_REVISION, 'weights_sha256':digest(model_path/'model.safetensors'),
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,
                       'device':'cpu','dtype':'float32','threads':2},
        'config':{'rank':4,'alpha':4,'learning_rate':.001,'steps':12,'seed':42,
                  'train_examples':4,'validation_examples':4,'test_examples':16,
                  'target_modules':names,'trainable_parameters':trainable,
                  'objective':'answer-only causal CE; no input labels; original EOS included',
                  'selection':'minimum validation loss among steps 0/4/8/12; test never selects checkpoint',
                  'format':'teaching q/v LoRA, not PEFT; attach same modules before loading adapter.pt'},
        'initial_logits_equal':True,'first_gradient_norm_sum':first_gradient,
        'trained_parameter_change_norm_sum':trained_change,'frozen_parameters_sha256':frozen_before,
        'frozen_parameters_unchanged':True,'history':history,'selected_step':selected_step,
        'adapter_sha256':digest(path),'reload_tokens_equal':same,
        'test_before':before,'test_after':after,'test_reloaded':reloaded,
        'metrics':{'before':evaluate(before),'after':evaluate(after),'reloaded':evaluate(reloaded)}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-training',action='store_true')
    parser.add_argument('--model-path',type=Path)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/lora')
    parser.add_argument('--report',type=Path,default=ROOT/'lora_results.json')
    args = parser.parse_args()
    if args.run_training:
        if args.model_path is None or args.model_path.name != MODEL_REVISION: parser.error('Use the pinned snapshot')
        if args.output_dir.resolve()==ROOT.resolve(): parser.error('Keep artifacts in a separate output directory')
        report=run(args.model_path,args.output_dir)
        (args.output_dir/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    else:
        report=json.loads(args.report.read_text())
        if report['task_reference_sha256']!=digest(DEFAULT_REPORT): raise ValueError('Task reference changed')
        for name,key in (('before','test_before'),('after','test_after'),('reloaded','test_reloaded')):
            if evaluate(report[key])!=report['metrics'][name]: raise ValueError('Metrics differ from outputs')
    print(json.dumps({'selected_step':report['selected_step'],'metrics':report['metrics']},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
