"""Tests for Chapter 5: LLM Basics"""
import numpy as np


class TestScalingLaws:
    """Test scaling laws"""

    def test_loss_decreases_with_model_size(self, seed, load_code_module):
        """Test that loss decreases with model size"""
        scaling_laws = load_code_module("code/ch05_llm_basics/scaling_laws.py")
        model_sizes = np.array([1, 10, 100, 1000])

        # Chinchilla scaling law: loss ~ 1 / N^0.07
        losses = scaling_laws.power_law(model_sizes, a=1.0, alpha=0.07)

        # Check that loss decreases
        for i in range(len(losses) - 1):
            assert losses[i] > losses[i + 1]

    def test_loss_decreases_with_data_size(self, seed, load_code_module):
        """Test that loss decreases with data size"""
        scaling_laws = load_code_module("code/ch05_llm_basics/scaling_laws.py")
        data_sizes = np.array([1, 10, 100, 1000])

        # Chinchilla scaling law: loss ~ 1 / D^0.09
        losses = scaling_laws.power_law(data_sizes, a=1.0, alpha=0.09)

        # Check that loss decreases
        for i in range(len(losses) - 1):
            assert losses[i] > losses[i + 1]


class TestTokenization:
    """Test tokenization"""

    def test_token_count(self, seed, load_code_module):
        """Test token counting"""
        bpe = load_code_module("code/ch05_llm_basics/bpe_tokenization.py")
        corpus = ["low", "lower", "newest", "widest"]

        vocab = bpe.get_vocab(corpus)
        merges, vocab_sizes = bpe.run_bpe(corpus, num_merges=3)

        assert len(vocab) == len(corpus)
        assert len(merges) == 3
        assert vocab_sizes[-1] < vocab_sizes[0]


class TestChapter5Demos:
    """Test chapter 5 demo scripts"""

    def test_autoregressive_generation(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/autoregressive_generation.py")
        result = demo.run_experiment()

        assert len(result["tokens"]) == 10
        assert result["temperature_0_2"].shape == (10,)
        assert result["temperature_1_0"].shape == (10,)
        assert result["temperature_2_0"].shape == (10,)
        assert result["top_k"].shape == (10,)
        assert result["top_p"].shape == (10,)
        assert np.isclose(result["temperature_1_0"].sum(), 1.0)
        assert np.isclose(result["top_k"].sum(), 1.0)
        assert np.isclose(result["top_p"].sum(), 1.0)
        assert np.count_nonzero(result["top_k"]) == 3
        assert np.count_nonzero(result["top_p"]) <= 10

    def test_training_data_composition(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/training_data_composition.py")
        result = demo.run_experiment()

        assert len(result["source_labels"]) == 5
        assert result["token_shares"].shape == (5,)
        assert np.isclose(result["token_shares"].sum(), 100.0)
        assert result["target_metric"].shape == result["guardrail_metric"].shape
        assert len(result["version_fields"]) >= 5
        assert np.any(result["target_metric"] > result["guardrail_metric"])
        assert np.any(result["target_metric"] < result["guardrail_metric"])

    def test_model_families_evolution(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/model_families_evolution.py")
        result = demo.run_experiment()

        assert len(result["architectures"]) == 4
        assert len(result["delivery_modes"]) == 2
        assert len(result["evidence_dimensions"]) >= 5
        assert {row[0] for row in result["architectures"]} == {
            "Encoder",
            "Encoder–Decoder",
            "Dense Decoder",
            "MoE Decoder",
        }

    def test_lora_visualization(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/lora_visualization.py")
        result = demo.run_experiment(seed=42)

        assert result["ranks"].shape == (6,)
        assert result["errors"].shape == (6,)
        assert result["parameter_ratios"].shape == (6,)
        assert result["errors"][0] > result["errors"][-1]
        assert result["parameter_ratios"][0] < result["parameter_ratios"][-1]
        assert result["errors"][2] < 1e-10
        assert np.isfinite(result["errors"]).all()
        assert np.isfinite(result["parameter_ratios"]).all()

    def test_rlhf_pipeline(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/rlhf_pipeline.py")
        result = demo.run_experiment(seed=42)

        assert result["reward_curve"].shape == result["steps"].shape
        assert result["kl_curve"].shape == result["steps"].shape
        assert len(result["method_rows"]) == 3
        assert len(result["evaluation_checks"]) >= 5
        assert result["reward_curve"][-1] > result["reward_curve"][0]
        assert np.isfinite(result["kl_curve"]).all()

    def test_benchmark_comparison(self, load_code_module):
        demo = load_code_module("code/ch05_llm_basics/benchmark_comparison.py")
        result = demo.run_experiment()

        assert result["candidates"] == ["Candidate A", "Candidate B", "Candidate C"]
        assert len(result["metrics"]) == 3
        assert all(values.shape == (3,) for values in result["metrics"].values())
        assert result["confidence_half_width"].shape == (3,)
        assert result["latency_ms"].shape == (3,)
        winners = {
            name: int(np.argmax(values)) for name, values in result["metrics"].items()
        }
        assert len(set(winners.values())) > 1
