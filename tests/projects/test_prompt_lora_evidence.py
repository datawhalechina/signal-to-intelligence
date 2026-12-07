"""Recompute the saved Prompt and LoRA comparisons without loading a model."""

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_evaluation_exercise_uses_the_saved_paired_lora_outputs():
    report = ROOT / "projects/prompt_comparison/lora_results.json"
    data = json.loads(report.read_text())
    before = {row["id"]: row for row in data["test_before"]}
    after = {row["id"]: row for row in data["test_after"]}
    assert before.keys() == after.keys()

    def score(entry):
        return json.loads(entry["raw_output"])["label"] == entry["expected"]

    pairs = {sample_id: (score(entry), score(after[sample_id])) for sample_id, entry in before.items()}
    assert {sample_id: pairs[sample_id] for sample_id in ("299", "104", "1203")} == {
        "299": (False, True), "104": (True, False), "1203": (False, False),
    }
    assert sum(pair == (False, True) for pair in pairs.values()) == 2
    assert sum(pair == (True, False) for pair in pairs.values()) == 3


def test_prompt_and_lora_comparisons_share_the_logged_baseline():
    project = ROOT / "projects/prompt_comparison"
    source = (project / "reference_results.json").read_bytes()
    prompt = json.loads(source)
    lora = json.loads((project / "lora_results.json").read_text())
    assert hashlib.sha256(source).hexdigest() == lora["task_reference_sha256"]
    assert prompt["model"]["revision"] == lora["model_revision"]

    def labels(rows):
        return {row["id"]: (row["expected"], json.loads(row["raw_output"])["label"]) for row in rows}

    baseline = labels(prompt["outputs"]["zero_shot"]["test"])
    examples = labels(prompt["outputs"]["few_shot"]["test"])
    adapted = labels(lora["test_after"])
    assert baseline == labels(lora["test_before"])
    assert baseline.keys() == examples.keys() == adapted.keys()
    for cases in (examples, adapted):
        assert all(expected == baseline[key][0] for key, (expected, _) in cases.items())
    assert [sum(expected == actual for expected, actual in cases.values())
            for cases in (baseline, examples, adapted)] == [13, 11, 12]
    prompt_pairs = [
        (expected == prediction, expected == examples[sample_id][1])
        for sample_id, (expected, prediction) in baseline.items()
    ]
    assert [prompt_pairs.count(pair) for pair in ((False, True), (True, False), (False, False))] == [1, 3, 2]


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
