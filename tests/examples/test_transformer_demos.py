"""Check Transformer demonstration outputs and optional graph support."""

import numpy as np
import pytest


class TestTransformerDemos:
    """Test chapter 4 demo scripts"""

    def test_scaled_attention_statistics(self, load_code_module):
        scaled_attention = load_code_module(
            "code/ch04_transformer/scaled_attention_demo.py"
        )
        result = scaled_attention.run_experiment(seed=42)

        assert result["dims"].shape == (4,)
        assert result["raw_score_stds"].shape == (4,)
        assert result["scaled_score_stds"].shape == (4,)
        assert result["raw_softmax_peaks"].shape == (4,)
        assert result["scaled_softmax_peaks"].shape == (4,)
        assert np.all(result["raw_score_stds"] > result["scaled_score_stds"])
        assert np.isfinite(result["raw_score_stds"]).all()
        assert np.isfinite(result["scaled_score_stds"]).all()
        assert np.isfinite(result["raw_softmax_peaks"]).all()
        assert np.isfinite(result["scaled_softmax_peaks"]).all()

    def test_causal_mask_properties(self, load_code_module):
        causal_mask = load_code_module("code/ch04_transformer/causal_mask_demo.py")
        result = causal_mask.run_experiment(seed=42)

        assert result["scores"].shape == (8, 8)
        assert result["bidirectional_weights"].shape == (8, 8)
        assert result["causal_weights"].shape == (8, 8)
        assert result["bidirectional_output"].shape == (8, 16)
        assert result["causal_output"].shape == (8, 16)
        assert np.allclose(np.sum(result["bidirectional_weights"], axis=1), 1.0)
        assert np.allclose(np.sum(result["causal_weights"], axis=1), 1.0)
        assert np.allclose(
            np.triu(result["causal_weights"], k=1),
            0.0,
            atol=1e-8,
        )
        assert np.isfinite(result["output_diffs"]).all()
        assert np.any(result["output_diffs"] > 0)

        for query, keys in enumerate(result["causal_top"]):
            visible = result["causal_weights"][query, : query + 1]
            assert len(keys) == min(3, query + 1)
            assert np.all((keys >= 0) & (keys <= query))
            np.testing.assert_allclose(visible[keys], np.sort(visible)[::-1][:3])

    def test_position_encoding_reports_finite_window_statistics(
        self, load_code_module, tmp_path, monkeypatch, capsys
    ):
        (tmp_path / "assets").mkdir()
        monkeypatch.chdir(tmp_path)
        demo = load_code_module("code/ch04_transformer/positional_encoding.py")
        summary = capsys.readouterr().out

        assert "Offset 1:" in summary and "Offset 8:" in summary
        np.testing.assert_allclose(demo.gram_matrix.diagonal(), np.mean(demo.pe_subset**2, axis=0))
        assert np.isclose(demo.sim_01, demo.sim_12)
        assert not np.isclose(demo.sim_01, demo.similarity)

    def test_graph_theory_demo_properties(self, load_code_module):
        pytest.importorskip("networkx", reason="Optional graph demo requires networkx")
        graph_demo = load_code_module("code/ch04_transformer/graph_theory_demo.py")
        result = graph_demo.run_experiment(seed=42)

        assert result["adjacency_matrix"].shape == (5, 5)
        assert np.allclose(result["adjacency_matrix"], result["adjacency_matrix"].T)
        assert result["dfs_order"][0] == 0
        assert result["bfs_order"][0] == 0
        assert len(result["dfs_order"]) == 5
        assert len(result["bfs_order"]) == 5
        assert result["attention_weights"].shape == (4, 4)
        assert np.isclose(result["eigenvalues"][0], 0.0)
        assert result["is_connected"] is True
        assert result["connected_components"] == 1
        assert (0, 4) in result["shortest_paths"]
