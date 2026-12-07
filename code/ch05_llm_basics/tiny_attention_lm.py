"""CPU/NumPy 实验：因果注意力 → 下一 token 训练 → 逐步生成。

单头注意力加残差与词表投影，不含 FFN、LayerNorm 或多层堆叠，
不是完整 Transformer/LLM。微型人工语料只用于检查计算闭环。
"""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_spec = spec_from_file_location(
    "tiny_lm_attention_core", Path(__file__).resolve().parents[1] / "ch04_transformer/attention_core.py"
)
_core = module_from_spec(_spec)
_spec.loader.exec_module(_core)

CORPUS = [f"{color} {noun} {verb}" for color, verb in [("red", "rises"), ("blue", "falls")]
          for noun in ["signal", "tone", "wave"]]
TOKENS = ["<bos>", "<eos>", "red", "blue", "signal", "tone", "wave", "rises", "falls"]
OUTPUT_PATH = Path("assets/ch05_tiny_attention_lm.png")


class TinyAttentionLM:
    def __init__(self, d_model=12, seed=42):
        self.tokens = TOKENS.copy()
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        rng = np.random.RandomState(seed)
        self.embedding = rng.normal(0, 0.2, (len(self.tokens), d_model))
        self.wq = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
        self.wk = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
        self.wv = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
        self.wo = rng.normal(0, 0.2, (d_model, len(self.tokens)))
        self.bias = np.zeros(len(self.tokens))

    def encode(self, text):
        return np.array([self.token_to_id[token] for token in text.split()], dtype=int)

    def forward(self, ids):
        ids = np.asarray(ids, dtype=int)
        if ids.ndim != 1 or len(ids) == 0:
            raise ValueError("ids must be a nonempty token sequence")
        d = self.embedding.shape[1]
        position = np.arange(len(ids))[:, None]
        frequencies = 10000.0 ** (-np.arange(d)[None, :] / d)
        # 固定正弦位置表示；不使用未来输入或序列总体统计量。
        x = self.embedding[ids] + 0.1 * np.sin(position * frequencies)
        q, k, v = x @ self.wq, x @ self.wk, x @ self.wv
        output, weights = _core.scaled_dot_product_attention(q, k, v, _core.causal_mask(len(ids)))
        hidden = x + output
        logits = hidden @ self.wo + self.bias
        return logits, weights, (ids, x, q, k, v, hidden)

    def loss_and_gradients(self, ids, targets):
        logits, a, cache = self.forward(ids)
        ids, x, q, k, v, hidden = cache
        shifted = logits - logits.max(axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        loss = -log_probs[np.arange(len(ids)), targets].mean()
        dz = np.exp(log_probs)
        dz[np.arange(len(ids)), targets] -= 1
        dz /= len(ids)
        dh = dz @ self.wo.T
        da, dv = dh @ v.T, a.T @ dh
        ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
        dq = ds @ k / np.sqrt(q.shape[1])
        dk = ds.T @ q / np.sqrt(q.shape[1])
        dx = dh + dq @ self.wq.T + dk @ self.wk.T + dv @ self.wv.T
        de = np.zeros_like(self.embedding)
        np.add.at(de, ids, dx)  # 重复 token 的梯度需要累加。
        return float(loss), {
            "embedding": de, "wq": x.T @ dq, "wk": x.T @ dk,
            "wv": x.T @ dv, "wo": hidden.T @ dz, "bias": dz.sum(axis=0),
        }

    def train(self, corpus=CORPUS, epochs=300, learning_rate=0.2):
        if not corpus or epochs < 1:
            raise ValueError("corpus must be nonempty and epochs positive")
        examples = [self.encode(f"<bos> {text} <eos>") for text in corpus]
        losses = []
        for _ in range(epochs):
            accumulated = {}
            loss, count = 0.0, 0
            for sequence in examples:
                value, gradients = self.loss_and_gradients(sequence[:-1], sequence[1:])
                size = len(sequence) - 1
                loss += value * size
                count += size
                for name, gradient in gradients.items():
                    accumulated[name] = accumulated.get(name, 0) + gradient * size
            losses.append(loss / count)
            for name, gradient in accumulated.items():
                setattr(self, name, getattr(self, name) - learning_rate * gradient / count)
        return losses

    def generate(self, prefix="<bos> red", max_new_tokens=6, temperature=1.0, seed=42, greedy=False):
        if temperature <= 0 or max_new_tokens < 0:
            raise ValueError("temperature must be positive and token limit nonnegative")
        ids = self.encode(prefix).tolist()
        rng = np.random.RandomState(seed)
        trace = []
        if ids[-1] == self.token_to_id["<eos>"]:
            return ids, trace
        for _ in range(max_new_tokens):
            logits, _, _ = self.forward(ids)  # 每次用增长后的上下文重新计算。
            probabilities = _core.stable_softmax(logits[-1] / temperature)
            token = int(np.argmax(probabilities) if greedy else rng.choice(len(self.tokens), p=probabilities))
            trace.append({"prefix_ids": ids.copy(), "logits": logits[-1].copy(),
                          "probabilities": probabilities.copy(), "token_id": token})
            ids.append(token)
            if token == self.token_to_id["<eos>"]:
                break
        return ids, trace


def run_experiment(seed=42, epochs=300):
    model = TinyAttentionLM(seed=seed)
    learning_trace = trace_learning_step(TinyAttentionLM(seed=seed))
    losses = model.train(epochs=epochs)
    ids, trace = model.generate(greedy=True)
    other, _ = model.generate(prefix="<bos> blue", greedy=True)
    return {"model": model, "losses": losses, "ids": ids, "trace": trace, "blue_ids": other,
            "learning_trace": learning_trace, "trained_forward": trace_forward(model)}


def trace_forward(model, text="<bos> red signal rises <eos>"):
    """Expose each tensor of the same teacher-forced forward pass."""
    sequence = model.encode(text)
    ids, targets = sequence[:-1], sequence[1:]
    logits, weights, cache = model.forward(ids)
    _, x, q, k, v, hidden = cache
    probabilities = _core.stable_softmax(logits)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    token_losses = -log_probs[np.arange(len(ids)), targets]
    return {"tokens": model.tokens.copy(), "input_ids": ids.tolist(), "target_ids": targets.tolist(),
            "embedding": model.embedding[ids].tolist(), "position_added": x.tolist(),
            "q": q.tolist(), "k": k.tolist(), "v": v.tolist(),
            "mask_allowed": (_core.causal_mask(len(ids)) == 0).tolist(),
            "attention_weights": weights.tolist(), "attention_output": (weights @ v).tolist(),
            "hidden": hidden.tolist(), "logits": logits.tolist(),
            "probabilities": probabilities.tolist(), "token_losses": token_losses.tolist(),
            "mean_cross_entropy": float(token_losses.mean())}


def trace_learning_step(model, learning_rate=0.05):
    """One explicit sentence update on a separate model, not a corpus update."""
    before = trace_forward(model)
    loss, gradients = model.loss_and_gradients(np.array(before["input_ids"]), np.array(before["target_ids"]))
    parameters = {name: getattr(model, name).copy() for name in gradients}
    for name, gradient in gradients.items():
        setattr(model, name, parameters[name] - learning_rate * gradient)
    return {"scope": "one sentence; separate from full-corpus training", "learning_rate": learning_rate,
            "before": before, "after": trace_forward(model), "loss_before": loss,
            "parameter_updates": {name: {"before": parameters[name].tolist(),
                                          "gradient": gradient.tolist(),
                                          "after": getattr(model, name).tolist()}
                                  for name, gradient in gradients.items()}}


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(np.arange(1, len(result["losses"]) + 1), result["losses"])
    axes[0].set(xlabel="Full-corpus SGD updates", ylabel="Mean token cross-entropy (nats)",
                title="Teacher forcing: six artificial sentences")
    model = result["model"]
    prefix = model.encode("<bos> red signal")
    _, weights, _ = model.forward(prefix)
    im = axes[1].imshow(weights, vmin=0, vmax=1, cmap="viridis")
    labels = [model.tokens[i] for i in prefix]
    axes[1].set_xticks(range(len(labels)), labels, rotation=35)
    axes[1].set_yticks(range(len(labels)), labels)
    axes[1].set(title="Learned causal attention", xlabel="Key", ylabel="Query")
    fig.colorbar(im, ax=axes[1], label="Weight")
    axes[2].axis("off")
    lines = ["Greedy generation: recompute each step", ""]
    for step in result["trace"]:
        prefix_text = " ".join(model.tokens[i] for i in step["prefix_ids"])
        token = model.tokens[step["token_id"]]
        lines.append(f"{prefix_text}\n  -> {token} (p={step['probabilities'][step['token_id']]:.3f})")
    axes[2].text(0, 1, "\n".join(lines), va="top", fontsize=10)
    fig.suptitle("Tiny trainable causal attention LM (not a complete Transformer)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Train a tiny causal attention model.")
    parser.add_argument("--output-dir", type=Path, help="Save the figure and trace together here")
    args = parser.parse_args()
    result = run_experiment()
    print(f"Training cross-entropy: {result['losses'][0]:.4f} -> {result['losses'][-1]:.4f} nats")
    for name in ["ids", "blue_ids"]:
        print(" ".join(result["model"].tokens[i] for i in result[name]))
    print("Artificial training corpus only: no language understanding or held-out quality claim.")
    figure_path = OUTPUT_PATH if args.output_dir is None else args.output_dir / OUTPUT_PATH.name
    print(plot_results(result, output_path=figure_path))
    report = {"learning_trace": result["learning_trace"], "trained_forward": result["trained_forward"],
              "generation": [{key: value.tolist() if isinstance(value, np.ndarray) else value
                              for key, value in step.items()} for step in result["trace"]]}
    report_dir = args.output_dir if args.output_dir is not None else Path("data/generated/ch05_learning_trace")
    path = report_dir / "trace.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    trace = result["learning_trace"]
    print(f"Separate single-sentence update: {trace['loss_before']:.6f} -> {trace['after']['mean_cross_entropy']:.6f}")
    print(f"Forward tensors, parameter update and generation trace: {path}")


if __name__ == "__main__":
    main()
