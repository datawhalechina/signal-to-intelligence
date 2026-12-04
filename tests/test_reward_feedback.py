import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_group_statistics_and_zero_variance(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    assert np.allclose(m.relative_advantages([1,0,1,0]),[1,-1,1,-1])
    assert np.allclose(m.relative_advantages([1,1,1,1]),0)
    assert np.allclose(m.relative_advantages([11,10,11,10]),m.relative_advantages([1,0,1,0]))
    for values in ([1],[],[1,np.nan],[0,np.inf]):
        with pytest.raises(ValueError): m.relative_advantages(values)


def test_clipping_both_signs_and_exact_kl(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    assert np.allclose(m.clipped_terms([.6,.6,1.4,1.4],[1,-1,1,-1]),[.6,-.8,1.2,-1.4])
    p=np.array([.3,.2,.3,.2]); q=np.full(4,.25)
    assert m.exact_kl(p,p)==0
    assert m.exact_kl(p,q)==pytest.approx(float(np.sum(p*np.log(p/q))))
    assert m.run_experiment()['parameter_update'] is False
    assert m.run_experiment()['model_sampling'] is False
    zero=m.surrogate(p,q,q,np.arange(4),[1,1,1,1])
    assert zero<0  # Zero reward advantage does not remove the reference penalty.
    for bad in ([0,.5,.25,.25],[.2,.2,.2,.2]):
        with pytest.raises(ValueError): m.exact_kl(bad,q)


def test_current_old_and_reference_have_separate_roles(load_code_module):
    m=load_code_module('code/ch05_llm_basics/grpo_math.py')
    p=np.array([.3,.2,.3,.2]); old=np.full(4,.25)
    a=m.surrogate(p,old,old,np.arange(4),[1,0,1,0])
    b=m.surrogate(p,old,p,np.arange(4),[1,0,1,0])
    assert b>a


def test_lora_saved_checks_and_quality_are_separate():
    from projects.prompt_comparison.main import evaluate
    r=json.loads((ROOT/'projects/prompt_comparison/lora_results.json').read_text())
    assert r['initial_logits_equal'] and r['reload_tokens_equal'] and r['frozen_parameters_unchanged']
    assert r['first_gradient_norm_sum']['lora_A']==0 and r['first_gradient_norm_sum']['lora_B']>0
    assert r['trained_parameter_change_norm_sum']>0
    assert r['selected_step']==min(r['history'],key=lambda x:x['validation_loss'])['step']==8
    for name,key in (('before','test_before'),('after','test_after'),('reloaded','test_reloaded')):
        assert evaluate(r[key])==r['metrics'][name]
    assert r['metrics']['before']['correct']==13 and r['metrics']['after']['correct']==12


def test_workstation_records_match_summary_and_frozen_task():
    from projects.prompt_comparison.workstation import summary
    from projects.prompt_comparison.main import DEFAULT_REPORT,digest
    r=json.loads((ROOT/'projects/prompt_comparison/workstation_results.json').read_text())
    assert r['reference_sha256']==digest(DEFAULT_REPORT)
    assert r['all_task_outputs_match_reference']
    for mode in ('zero_shot','few_shot'):
        rows=[x for x in r['records'] if x['mode']==mode]
        assert summary(rows)==r['summary'][mode]
        assert len(rows)==48 and len({x['id'] for x in rows})==16
        assert all(x['output_tokens']==7 for x in rows)
        assert all(0<x['ttft_seconds']<x['seconds'] for x in rows)
    assert {(x['input_tokens'],x['positions']) for x in r['controlled_forward']}=={(64,4),(64,16),(256,4),(256,16)}


def test_teaching_lora_freezes_base_and_restores_adapter():
    torch=pytest.importorskip('torch')
    from projects.prompt_comparison.lora_training import attach_lora,adapter_state,restore_adapter
    model=torch.nn.Module()
    model.q_proj=torch.nn.Linear(3,2)
    x=torch.tensor([[1.,2.,3.]])
    before=model.q_proj(x).detach().clone()
    attach_lora(model,rank=1,alpha=1)
    assert torch.equal(before,model.q_proj(x))
    model.q_proj(x).sum().backward()
    assert torch.equal(model.q_proj.lora_A.grad,torch.zeros_like(model.q_proj.lora_A))
    assert model.q_proj.base.weight.grad is None
    state=adapter_state(model)
    with torch.no_grad(): model.q_proj.lora_B.add_(1)
    restore_adapter(model,state)
    assert torch.equal(before,model.q_proj(x))


def test_signal_migration_is_explicit_without_claiming_rl_training():
    main=(ROOT/'docs/05_llm_basics/05_rl_alignment.md').read_text()
    topic=(ROOT/'docs/05_llm_basics/extensions/agentic_rl.md').read_text()
    assert 'LMS 的幅值残差与回答奖励不是同一数学量' in main
    assert '参数更新' in main and 'GRPO' in main
    assert '合成订单、固定规则和只读工具演示执行轨迹' in topic
    assert '训练策略则需要可采样模型、环境重置、可靠奖励、参数更新与独立测试' in topic
    assert 'loss mask 排除某些目标' in topic


def test_feedback_vocabulary_and_task_finetuning_entry_are_consistent():
    docs = ROOT / 'docs'
    glossary = (docs / 'appendix/G_glossary.md').read_text(encoding='utf-8')
    for term in ('反馈', '奖励', '优势', '损失函数', '梯度', '参数更新'):
        assert f'**{term}**' in glossary
    main = (docs / '05_llm_basics/05_rl_alignment.md').read_text(encoding='utf-8')
    assert '取其负值作为要最小化的损失' in main
    assert r'\begin{aligned}' in main and r'\hat A_i&=' in main
    application = (docs / '06_llm_applications/02_finetuning.md').read_text(encoding='utf-8')
    assert '小规模-lora-更新与独立重载' in application
    assert '13/16 降至 12/16' in application
    assert '默认命令读取已有记录' in application


def test_maintenance_does_not_call_completed_lora_training_pending():
    text = (ROOT / 'docs/appendix/E_construction_history.md').read_text(encoding='utf-8')
    assert '真实微调、完整 RAG 生成和真实模型工具选择仍属于后续实验' not in text
    assert '尚未实测的模型微调、重载和服务集成' not in text
    assert '真实 GRPO 与 Agentic RL 参数训练也尚未执行' in text


