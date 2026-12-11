"""Matplotlib visualization of TinyZero GRPO training and evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def generate_all_plots(results_dir: str | Path = "results") -> list[Path]:
    """Generate all 6 experiment plots from saved JSON/JSONL metrics."""
    res_dir = Path(results_dir)
    plot_dir = res_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(res_dir / "train_metrics.jsonl")
    eval_rows = _load_jsonl(res_dir / "eval_metrics.jsonl")
    baseline = _load_json(res_dir / "baseline_eval.json")
    final_eval = _load_json(res_dir / "final_eval.json")

    generated: list[Path] = []

    # 1. Evaluation accuracy versus training steps
    if eval_rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        steps = [r["step"] for r in eval_rows]
        accs = [100.0 * r["overall_greedy_accuracy"] for r in eval_rows]
        if baseline is not None:
            steps = [0] + steps
            accs = [100.0 * baseline["overall_greedy_accuracy"]] + accs
        ax.plot(steps, accs, marker="o", linewidth=2, color="#2563eb", label="Held-out Greedy Accuracy")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Evaluation Accuracy vs. Training Steps")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "eval_accuracy_vs_steps.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 2. Evaluation accuracy versus elapsed time
    if eval_rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        mins = [r["elapsed_s"] / 60.0 for r in eval_rows]
        accs = [100.0 * r["overall_greedy_accuracy"] for r in eval_rows]
        if baseline is not None:
            mins = [0.0] + mins
            accs = [100.0 * baseline["overall_greedy_accuracy"]] + accs
        ax.plot(mins, accs, marker="o", linewidth=2, color="#059669", label="Held-out Greedy Accuracy")
        ax.set_xlabel("Elapsed Training Time (minutes)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Evaluation Accuracy vs. Elapsed Time")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "eval_accuracy_vs_time.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 3. Training reward versus steps
    if train_rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        steps = [r["step"] for r in train_rows]
        rewards = [r["mean_reward"] for r in train_rows]
        valid_pct = [r["valid_expr_pct"] / 100.0 for r in train_rows]
        ax.plot(steps, rewards, marker=".", linewidth=1.8, color="#7c3aed", label="Mean Training Reward")
        ax.plot(steps, valid_pct, linestyle="--", linewidth=1.4, color="#f59e0b", label="Valid Expr Rate (0-1)")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Score")
        ax.set_title("Training Reward vs. Steps")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "train_reward_vs_steps.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 4. Completion length versus steps
    if train_rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        steps = [r["step"] for r in train_rows]
        lengths = [r["avg_completion_tokens"] for r in train_rows]
        ax.plot(steps, lengths, marker=".", linewidth=1.8, color="#dc2626", label="Avg Completion Tokens")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Tokens")
        ax.set_title("Completion Length vs. Steps")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "completion_length_vs_steps.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 5. Accuracy by difficulty before and after training
    if baseline is not None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        diffs = sorted(baseline["by_difficulty"].keys(), key=int)
        x = list(range(len(diffs)))
        base_greedy = [100.0 * baseline["by_difficulty"][d]["greedy_accuracy"] for d in diffs]
        width = 0.35

        if final_eval is not None:
            after_greedy = [100.0 * final_eval["by_difficulty"][d]["greedy_accuracy"] for d in diffs]
            ax.bar([i - width / 2 for i in x], base_greedy, width=width, color="#94a3b8", label="Before RL (Greedy)")
            ax.bar([i + width / 2 for i in x], after_greedy, width=width, color="#2563eb", label="After RL (Greedy)")
        else:
            ax.bar([i - width / 2 for i in x], base_greedy, width=width, color="#94a3b8", label="Baseline Greedy")
            if baseline.get("overall_pass_at_k") is not None:
                base_passk = [100.0 * baseline["by_difficulty"][d].get("pass_at_k", 0.0) for d in diffs]
                k_n = baseline.get("pass_at_k_n", 8)
                ax.bar([i + width / 2 for i in x], base_passk, width=width, color="#38bdf8", label=f"Baseline pass@{k_n}")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{d} numbers" for d in diffs])
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy by Difficulty (Before vs. After Training)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        out = plot_dir / "accuracy_by_difficulty.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 6. Generation throughput versus time
    if train_rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        mins = [r["elapsed_s"] / 60.0 for r in train_rows]
        tps = [r["gen_tokens_per_sec"] for r in train_rows]
        ax.plot(mins, tps, marker=".", linewidth=1.8, color="#0d9488", label="Generation Tokens/sec")
        ax.set_xlabel("Elapsed Training Time (minutes)")
        ax.set_ylabel("Tokens / sec")
        ax.set_title("Generation Throughput vs. Time")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "throughput_vs_time.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TinyZero experiment plots.")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    paths = generate_all_plots(args.results_dir)
    print(f"[visualize] Generated {len(paths)} plots:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
