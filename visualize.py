"""Matplotlib visualization of TinyZero GRPO training, evaluation, and GPU metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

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
    if not path.exists() or path.stat().st_size == 0:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rolling_mean(values: Sequence[float], window: int = 15) -> list[float]:
    out: list[float] = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def generate_all_plots(results_dir: str | Path = "results") -> list[Path]:
    """Generate all core and diagnostic experiment plots from saved JSON/JSONL metrics."""
    res_dir = Path(results_dir)
    plot_dir = res_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(res_dir / "train_metrics.jsonl")
    eval_rows = _load_jsonl(res_dir / "eval_metrics.jsonl")
    baseline = _load_json(res_dir / "baseline_eval.json")
    final_eval = _load_json(res_dir / "final_eval.json")

    generated: list[Path] = []

    # 1. Evaluation accuracy versus training steps (overall + per-difficulty)
    if eval_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        steps = [r["step"] for r in eval_rows]
        accs = [100.0 * r["overall_greedy_accuracy"] for r in eval_rows]
        if baseline is not None:
            steps = [0] + steps
            accs = [100.0 * baseline["overall_greedy_accuracy"]] + accs
        ax.plot(steps, accs, marker="o", linewidth=2.2, color="#2563eb", label="Overall Greedy Acc")

        diff_colors = {"2": "#10b981", "3": "#f59e0b", "4": "#ef4444", "5": "#8b5cf6"}
        for d, color in diff_colors.items():
            key = f"acc_d{d}"
            if all(key in r for r in eval_rows):
                d_steps = [r["step"] for r in eval_rows]
                d_accs = [100.0 * r[key] for r in eval_rows]
                if baseline is not None and d in baseline.get("by_difficulty", {}):
                    d_steps = [0] + d_steps
                    d_accs = [100.0 * baseline["by_difficulty"][d]["greedy_accuracy"]] + d_accs
                ax.plot(d_steps, d_accs, linestyle="--", linewidth=1.4, alpha=0.85, color=color, label=f"Diff {d}")

        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Evaluation Accuracy vs. Training Steps")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8.5)
        out = plot_dir / "eval_accuracy_vs_steps.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 2. Evaluation accuracy versus elapsed time
    if eval_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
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

    # 3. Training reward versus steps (raw + 15-step rolling mean)
    if train_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        steps = [r["step"] for r in train_rows]
        rewards = [r["mean_reward"] for r in train_rows]
        valid_pct = [r["valid_expr_pct"] / 100.0 for r in train_rows]
        ax.plot(steps, rewards, linewidth=0.9, alpha=0.3, color="#7c3aed", label="Mean Reward (raw)")
        ax.plot(steps, _rolling_mean(rewards, 15), linewidth=2.2, color="#7c3aed", label="Mean Reward (15-step avg)")
        ax.plot(steps, _rolling_mean(valid_pct, 15), linestyle="--", linewidth=1.8, color="#f59e0b", label="Valid Expr Rate (15-step avg)")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Score")
        ax.set_title("Training Reward & Valid Expression Rate vs. Steps")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out = plot_dir / "train_reward_vs_steps.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 4. Completion length versus steps (raw + rolling mean)
    if train_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        steps = [r["step"] for r in train_rows]
        lengths = [r["avg_completion_tokens"] for r in train_rows]
        ax.plot(steps, lengths, linewidth=0.9, alpha=0.3, color="#dc2626", label="Completion Tokens (raw)")
        ax.plot(steps, _rolling_mean(lengths, 15), linewidth=2.2, color="#dc2626", label="Completion Tokens (15-step avg)")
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
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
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
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        mins = [r["elapsed_s"] / 60.0 for r in train_rows]
        tps = [r["gen_tokens_per_sec"] for r in train_rows]
        ax.plot(mins, tps, linewidth=0.9, alpha=0.35, color="#0d9488", label="Gen Tokens/sec (raw)")
        ax.plot(mins, _rolling_mean(tps, 10), linewidth=2.2, color="#0d9488", label="Gen Tokens/sec (10-step avg)")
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

    # 7. GPU utilization & VRAM usage
    if train_rows and "gpu_util_pct" in train_rows[0]:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.0), sharex=True)
        steps = [r["step"] for r in train_rows]
        ax1.plot(steps, [r.get("gpu_util_pct", 0.0) for r in train_rows], color="#2563eb", linewidth=1.6, label="GPU Util %")
        ax1.set_ylabel("GPU Util (%)")
        ax1.set_ylim(-5, 105)
        ax1.set_title("GPU Utilization & VRAM Usage vs. Steps")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(steps, [r.get("gpu_mem_used_gb", 0.0) for r in train_rows], color="#059669", linewidth=1.8, label="Total VRAM Used (GB)")
        ax2.plot(steps, [r.get("gpu_mem_peak_gb", 0.0) for r in train_rows], linestyle="--", color="#f59e0b", linewidth=1.4, label="PyTorch Peak Alloc (GB)")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("VRAM (GB)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        out = plot_dir / "gpu_vram_and_util.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(out)

    # 8. RL Diagnostics (KL divergence, policy loss, zero-variance groups)
    if train_rows:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.0), sharex=True)
        steps = [r["step"] for r in train_rows]
        ax1.plot(steps, [r.get("kl_divergence", 0.0) for r in train_rows], color="#7c3aed", linewidth=1.6, label="KL Divergence")
        ax1.set_ylabel("KL")
        ax1.set_title("GRPO RL Diagnostics (KL Divergence & Zero-Variance Groups)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        zvar = [r.get("zero_var_group_pct", 0.0) for r in train_rows]
        ax2.plot(steps, _rolling_mean(zvar, 15), color="#dc2626", linewidth=2.0, label="Zero-Variance Groups % (15-step avg)")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("Zero-Var Groups (%)")
        ax2.set_ylim(-5, 105)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        out = plot_dir / "rl_diagnostics.png"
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
