"""Core numerical and behavioral checks for the Chapter 4→5 learning loop."""

import numpy as np
import pytest


def test_all_trainable_gradient_paths_match_cross_entropy(load_code_module):
    demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
    model = demo.TinyAttentionLM(d_model=4, seed=9)
    # A repeated token checks embedding-gradient accumulation.
    sequence = model.encode("<bos> red red signal <eos>")
    _, gradients = model.loss_and_gradients(sequence[:-1], sequence[1:])
    for name, gradient in gradients.items():
        parameter = getattr(model, name)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + 1e-6
            plus, _ = model.loss_and_gradients(sequence[:-1], sequence[1:])
            parameter[index] = original - 1e-6
            minus, _ = model.loss_and_gradients(sequence[:-1], sequence[1:])
            parameter[index] = original
            assert np.isclose(gradient[index], (plus - minus) / 2e-6, atol=1e-7)


def test_future_content_does_not_change_earlier_predictions(load_code_module):
    demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
    model = demo.TinyAttentionLM()
    first, weights, _ = model.forward(model.encode("<bos> red signal rises"))
    changed, _, _ = model.forward(model.encode("<bos> red tone falls"))
    prefix, _, _ = model.forward(model.encode("<bos> red"))
    assert np.allclose(first[:2], changed[:2])
    assert np.allclose(first[:2], prefix)
    assert np.allclose(np.triu(weights, 1), 0)
    assert np.allclose(weights.sum(axis=-1), 1)


def test_training_updates_every_parameter_group_and_uses_earlier_context(load_code_module):
    demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
    model = demo.TinyAttentionLM()
    names = ["embedding", "wq", "wk", "wv", "wo", "bias"]
    before = {name: getattr(model, name).copy() for name in names}
    losses = model.train()
    assert losses[-1] < losses[0] * 0.3
    for name in names:
        assert not np.allclose(before[name], getattr(model, name))
    # Same final token, different earlier color: history must affect prediction.
    for color, expected in [("red", "rises"), ("blue", "falls")]:
        logits, _, _ = model.forward(model.encode(f"<bos> {color} signal"))
        assert model.tokens[np.argmax(logits[-1])] == expected


def test_generation_recomputes_growing_prefix_and_stops_at_eos(load_code_module):
    demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
    result = demo.run_experiment()
    model, trace = result["model"], result["trace"]
    assert len(trace) >= 2
    previous = model.encode("<bos> red").tolist()
    for step in trace:
        assert step["prefix_ids"] == previous
        logits, _, _ = model.forward(previous)
        assert np.allclose(step["logits"], logits[-1])
        assert np.isclose(step["probabilities"].sum(), 1)
        previous.append(step["token_id"])
    assert previous == result["ids"]
    assert previous[-1] == model.token_to_id["<eos>"]
    assert model.generate(prefix="<eos>")[1] == []
    assert len(model.generate(max_new_tokens=1)[1]) == 1
    assert model.generate(max_new_tokens=0)[1] == []
    one, _ = model.generate(seed=19)
    two, _ = model.generate(seed=19)
    assert one == two


def test_invalid_sampling_parameters_are_rejected(load_code_module):
    sampling = load_code_module("code/ch05_llm_basics/autoregressive_generation.py")
    for temperature in [0, -1]:
        with pytest.raises(ValueError):
            sampling.apply_temperature(np.array([1., 2.]), temperature)
    for k in [0, 3, 1.5]:
        with pytest.raises(ValueError):
            sampling.top_k_filter(np.array([0.4, 0.6]), k)
    for p in [0, 1.1]:
        with pytest.raises(ValueError):
            sampling.top_p_filter(np.array([0.4, 0.6]), p)


def test_forward_trace_and_recorded_update_match_actual_computation(load_code_module):
    demo = load_code_module("code/ch05_llm_basics/tiny_attention_lm.py")
    report = demo.trace_learning_step(demo.TinyAttentionLM(seed=42))
    trace = report["before"]
    x, q, k, v = [np.asarray(trace[name]) for name in ("position_added", "q", "k", "v")]
    scores = q @ k.T / np.sqrt(q.shape[1])
    scores[~np.asarray(trace["mask_allowed"])] = -np.inf
    expected_weights = demo._core.stable_softmax(scores)
    assert np.allclose(trace["attention_weights"], expected_weights)
    assert np.allclose(trace["attention_output"], expected_weights @ v)
    assert np.allclose(trace["hidden"], x + expected_weights @ v)
    p = np.asarray(trace["probabilities"])
    assert np.isclose(trace["mean_cross_entropy"], -np.log(p[np.arange(len(p)), trace["target_ids"]]).mean())
    for update in report["parameter_updates"].values():
        assert np.allclose(update["after"], np.asarray(update["before"]) - report["learning_rate"] * np.asarray(update["gradient"]))
    assert report["after"]["mean_cross_entropy"] < trace["mean_cross_entropy"]
