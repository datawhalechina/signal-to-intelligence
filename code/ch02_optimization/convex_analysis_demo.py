"""Convexity mechanisms: stable step sizes, conditioning, bias-free comparisons.

Import defines functions only. Run the file to generate the chapter figure.
"""
from pathlib import Path
import json
import numpy as np

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "assets/ch02_convex_analysis.png"


def convex_function(x):
    return np.asarray(x)**2


def non_convex_function(x):
    return np.sin(x) + .1*np.asarray(x)**2


def grad_convex(x):
    return 2*x


def grad_non_convex(x):
    return np.cos(x) + .2*x


def rosenbrock(x, y):
    return (1-x)**2 + 100*(y-x**2)**2


def grad_rosenbrock(x, y):
    return np.array([-2*(1-x)-400*x*(y-x**2), 200*(y-x**2)])


def hessian_rosenbrock(x, y):
    return np.array([[2-400*y+1200*x*x, -400*x], [-400*x, 200]])


def gradient_descent(f, grad_f, x0, learning_rate=.01, max_iter=100, tolerance=1e-10):
    if (not np.isfinite(learning_rate) or learning_rate <= 0
            or isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1 or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("positive finite step, integer budget and nonnegative tolerance required")
    x = np.array(x0, dtype=float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("finite initial point required")
    history, losses = [x.copy()], [float(f(x))]
    if not np.isfinite(losses[0]):
        raise ValueError("finite initial objective required")
    for _ in range(max_iter):
        grad = np.asarray(grad_f(x), dtype=float)
        if grad.shape != x.shape or not np.isfinite(grad).all():
            raise ValueError("finite gradient with matching shape required")
        if np.linalg.norm(grad.ravel()) <= tolerance:
            break
        x = x - learning_rate*grad
        value = float(f(x))
        if not np.isfinite(x).all() or not np.isfinite(value):
            raise FloatingPointError("nonfinite iterate or objective")
        history.append(x.copy())
        losses.append(value)
    return np.array(history), np.array(losses)


def gradient_descent_2d(f, grad_f, x0, learning_rate=.001, max_iter=1000):
    return gradient_descent(lambda z: f(*z), lambda z: grad_f(*z), x0, learning_rate, max_iter)


def quadratic_function(x, A):
    return .5*np.asarray(x) @ A @ np.asarray(x)


def grad_quadratic(x, A):
    return A @ x


def create_matrix_with_condition_number(n, kappa, seed=42):
    if (isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2
            or not np.isfinite(kappa) or kappa < 1):
        raise ValueError("n>=2 and finite kappa>=1 required")
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return q @ np.diag(np.geomspace(1, kappa, n)) @ q.T


def run_experiment(seed=42):
    starts = [-2.5, -1., .5, 2.]
    convex = [gradient_descent(convex_function, grad_convex, x, .1, 100) for x in starts]
    nonconvex = [gradient_descent(non_convex_function, grad_non_convex, x, .05, 200) for x in starts]
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(2, 2)))
    x0 = q @ np.ones(2)
    conditions = {}
    for kappa in (1, 10, 100, 1000):
        matrix = create_matrix_with_condition_number(2, kappa, seed)
        L = float(np.linalg.eigvalsh(matrix)[-1])
        trajectory, loss = gradient_descent(lambda z: quadratic_function(z, matrix),
            lambda z: grad_quadratic(z, matrix), x0, 1/L, 100, tolerance=0)
        conditions[kappa] = {"matrix": matrix, "L": L, "step": 1/L,
                              "trajectory": trajectory, "loss": loss}
    matrix = conditions[1000]["matrix"]
    unstable = gradient_descent(lambda z: quadratic_function(z, matrix),
        lambda z: grad_quadratic(z, matrix), x0, .01, 12, tolerance=0)
    return {"starts": starts, "convex": convex, "nonconvex": nonconvex,
            "conditions": conditions, "unstable": unstable, "x0": x0}


def plot_results(result, output_path=OUTPUT_PATH):
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
        grid = np.linspace(-3, 5, 500)
        for ax, function, runs, title in (
            (axes[0, 0], convex_function, result["convex"], "凸二次函数：不同初值"),
            (axes[0, 1], non_convex_function, result["nonconvex"], "非凸函数：固定步长与预算")):
            ax.plot(grid, function(grid), color="black", alpha=.5)
            for start, (points, values) in zip(result["starts"], runs):
                ax.plot(points, values, marker=".", ms=2, label=f"初值 {start}")
            ax.set(title=title, xlabel="参数", ylabel="目标值")
            ax.legend(fontsize=8)
        ax = axes[0, 2]
        for kappa, row in result["conditions"].items():
            ax.semilogy(np.maximum(row["loss"]/row["loss"][0], 1e-16), label=f"条件数 {kappa}")
        ax.set(title="各组步长取 1/L，固定特征方向", xlabel="更新次数", ylabel="相对初始目标值")
        ax.legend(fontsize=8)
        ax = axes[1, 0]
        ax.semilogy(result["conditions"][1000]["loss"][:13], label="步长 0.001（1/L）")
        ax.semilogy(result["unstable"][1], label="步长 0.01（越界）")
        ax.set(title="同一矩阵：区分条件数与步长失稳", xlabel="更新次数", ylabel="目标值")
        ax.legend(fontsize=8)
        ax = axes[1, 1]
        for start, (_, values) in zip(result["starts"], result["nonconvex"]):
            ax.plot(values, label=f"初值 {start}")
        ax.set(title="非凸目标可为负，保留线性纵轴", xlabel="更新次数", ylabel="目标值")
        ax.legend(fontsize=8)
        ax = axes[1, 2]
        lam = np.linspace(0, 3, 300)
        ax.plot(lam, lam-.5*lam**2, label="对偶函数")
        ax.axhline(.5, ls="--", label="原问题最优值 0.5")
        ax.scatter([1], [.5], color="red", label="对偶最优乘子 1")
        ax.set(title="约束 x≥1：原始与对偶最优值", xlabel="非负乘子", ylabel="对偶值")
        ax.legend(fontsize=8)
        for ax in axes.flat:
            ax.grid(alpha=.2)
        fig.suptitle("凸性、求解步长与条件数：分别检查结构和执行", fontsize=16)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
    return output_path


def main():
    result = run_experiment()
    print(json.dumps({"data_kind": "constructed_objective_mechanisms",
        "stable_quadratics": {str(k): {"L": v["L"], "step": v["step"],
            "final_loss": float(v["loss"][-1]), "updates": len(v["loss"])-1,
            "gradient_norm": float(np.linalg.norm(v["matrix"] @ v["trajectory"][-1]))}
            for k, v in result["conditions"].items()},
        "oversized_step_final_loss": float(result["unstable"][1][-1])}, indent=2))
    print("Saved:", plot_results(result))


if __name__ == "__main__":
    main()
