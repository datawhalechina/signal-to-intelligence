"""Run lessons 4.1–5.1 from attention weights through vocabulary probabilities."""
import numpy as np


def test_three_positions_have_normalized_source_weights_not_class_probabilities(run_doc_example):
    scope = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    weights, output = scope["three_weights"], scope["three_output"]
    assert weights.shape == (3, 3) and output.shape == (3, 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    np.testing.assert_allclose(np.triu(weights, 1), 0)
    np.testing.assert_allclose(weights[2], [0.24825508, 0.24825508, 0.50348984], atol=1e-8)
    np.testing.assert_allclose(output[2], [0.75174492, 0.75174492], atol=1e-8)
    assert not np.isclose(output[2].sum(), 1)


def test_changing_future_position_preserves_earlier_outputs(run_doc_example):
    scope = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    np.testing.assert_allclose(scope["three_output"][:2], scope["changed_output"][:2])
    np.testing.assert_allclose(scope["three_weights"][:2], scope["changed_weights"][:2])
    assert not np.allclose(scope["three_output"][2], scope["changed_output"][2])


def test_removing_mask_admits_future_positions_on_the_same_input(run_doc_example):
    scope = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    assert scope["three_weights"][1, 2] == 0
    assert scope["unmasked_weights"][1, 2] > 0
    assert not np.allclose(scope["three_output"][1], scope["unmasked_output"][1])
    np.testing.assert_allclose(scope["three_output"][2], scope["unmasked_output"][2])


def test_two_heads_project_the_same_input_and_keep_weight_axes_separate(run_doc_example):
    single = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    multi = run_doc_example("04_transformer/02_multihead.md", "head_input =")
    np.testing.assert_array_equal(multi["head_input"][0], single["three_positions"])
    assert np.asarray(multi["head_weights"]).shape == (2, 3, 3)
    assert multi["head_output"].shape == (3, 2)
    np.testing.assert_allclose(multi["head_output"], multi["head_concat"] @ multi["w_o"])
    before, after = multi["head_weights"], multi["changed_head_weights"]
    assert not np.allclose(before[0], after[0])
    np.testing.assert_allclose(before[1], after[1])
    assert not np.allclose(multi["head_output"][:, 1], multi["changed_head_output"][:, 1])


def test_position_example_separates_position_vectors_from_causal_mask(run_doc_example):
    single = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    position = run_doc_example("04_transformer/03_positional_encoding.md", "position_inputs =")
    np.testing.assert_array_equal(position["position_inputs"], single["three_positions"])
    deltas = position["order_deltas"]
    np.testing.assert_allclose(deltas["no position, full"], 0, atol=1e-12)
    assert deltas["fixed position vectors, full"] > 0.1
    assert deltas["no position, causal"] > 0.1


def test_three_position_block_preserves_shapes_and_respects_causal_paths(run_doc_example):
    single = run_doc_example("04_transformer/01_attention.md", "three_positions =")
    block = run_doc_example("04_transformer/04_architecture.md", "block_input =")
    x, trace = block["block_input"], block["trace"]
    np.testing.assert_array_equal(x, single["three_positions"])
    np.testing.assert_allclose(trace["weights"], single["three_weights"])
    assert trace["weights"].shape == (3, 3) and trace["weights"][1, 2] == 0
    assert all(array.shape == x.shape for key, array in trace.items() if key != "weights")
    np.testing.assert_allclose(trace["attention_residual"], x + trace["attention"])
    np.testing.assert_allclose(trace["ffn_residual"], trace["h"] + trace["ffn"])
    np.testing.assert_allclose(trace["output"].mean(axis=-1), 0, atol=1e-12)

    run_block, ffn = block["trace_block"], block["ffn"]
    assert not np.allclose(run_block(block["changed_past"])["attention"][1], trace["attention"][1])
    future = x.copy()
    future[2] = [3., 1.]
    np.testing.assert_allclose(run_block(future)["output"][:2], trace["output"][:2])
    ffn_delta = ffn(block["changed_h"]) - trace["ffn"]
    assert np.any(np.abs(ffn_delta[0]) > 0)
    np.testing.assert_allclose(ffn_delta[1:], 0)


def test_prefix_readout_keeps_source_feature_and_vocabulary_axes_distinct(run_doc_example):
    scope = run_doc_example("05_llm_basics/01_pretraining.md", "prefix_model =")
    model = scope["prefix_model"]
    assert scope["prefix_ids"].tolist() == model.encode("<bos> red signal").tolist()
    assert scope["prefix_weights"].shape == (3, 3)
    assert scope["prefix_hidden"].shape == (3, 12)
    assert scope["prefix_logits"].shape == scope["prefix_probabilities"].shape == (3, 9)
    np.testing.assert_allclose(scope["prefix_scores"], scope["prefix_logits"])
    np.testing.assert_allclose(scope["prefix_probabilities"].sum(axis=1), 1)
    # Merely inspecting the head must not train or mutate any parameter.
    fresh = scope["prefix_demo"].TinyAttentionLM(seed=42)
    for name in ("embedding", "wq", "wk", "wv", "wo", "bias"):
        np.testing.assert_array_equal(getattr(model, name), getattr(fresh, name))


def test_prefix_matches_first_three_rows_of_the_existing_teacher_forced_trace(run_doc_example):
    scope = run_doc_example("05_llm_basics/01_pretraining.md", "prefix_model =")
    trace = scope["prefix_demo"].trace_forward(scope["prefix_model"])
    np.testing.assert_allclose(scope["prefix_hidden"], np.asarray(trace["hidden"])[:3])
    np.testing.assert_allclose(scope["prefix_probabilities"], np.asarray(trace["probabilities"])[:3])
    targets = scope["prefix_model"].encode("red signal rises")
    loss, _ = scope["prefix_model"].loss_and_gradients(scope["prefix_ids"], targets)
    expected = -np.log(scope["prefix_probabilities"][np.arange(3), targets]).mean()
    assert np.isclose(loss, expected)
