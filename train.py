"""GRPO training pipeline for TinyZero using TRL GRPOTrainer + LoRA."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from config import ExperimentConfig, resolve_runtime_settings
from dataset import (
    CountdownExample,
    generate_train_eval_splits,
    load_jsonl,
    save_jsonl,
    to_hf_dataset,
)
from evaluate import evaluate_model
from rewards import has_think_block, score_completion


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration to orthogonalize a 2D gradient matrix (FP32-safe on T4)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    """Muon (MomentUm Orthogonalized by Newton-Schulz) optimizer for 2D LoRA matrices.

    Uses Nesterov momentum + 5-step Newton-Schulz orthogonalization with AdamW-RMS
    update scaling (`0.2 * sqrt(max(m, n))`) for 2D parameters, and falls back to
    standard momentum SGD for any non-2D parameters.
    """

    def __init__(
        self,
        params,
        lr: float = 2e-5,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                if update.ndim == 2:
                    orth = _zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Match AdamW RMS update magnitude for rectangular LoRA matrices
                    scale = 0.2 * (max(update.shape[0], update.shape[1]) ** 0.5)
                    p.add_(orth, alpha=-lr * scale)
                else:
                    p.add_(update, alpha=-lr)
        return loss


def _query_gpu_stats() -> dict[str, float]:
    """Query live GPU utilization, VRAM usage, and temperature across all visible GPUs."""
    stats: dict[str, float] = {
        "gpu_mem_allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
        "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
        "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
        "gpu_util_pct": 0.0,
        "gpu_mem_used_gb": 0.0,
        "gpu_mem_total_gb": 0.0,
        "gpu_mem_util_pct": 0.0,
        "gpu_temp_c": 0.0,
    }
    if not torch.cuda.is_available():
        return stats
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip().splitlines()
        utils, used_list, tot_list, temps = [], [], [], []
        for idx, line in enumerate(lines):
            util, mem_used_mib, mem_tot_mib, temp = [float(x.strip()) for x in line.split(",")]
            utils.append(util)
            used_list.append(mem_used_mib)
            tot_list.append(mem_tot_mib)
            temps.append(temp)
            stats[f"gpu{idx}_util_pct"] = round(util, 1)
            stats[f"gpu{idx}_mem_used_gb"] = round(mem_used_mib / 1024.0, 3)
        if utils:
            stats["gpu_util_pct"] = round(sum(utils) / len(utils), 1)
            stats["gpu_mem_used_gb"] = round(sum(used_list) / 1024.0, 3)
            stats["gpu_mem_total_gb"] = round(sum(tot_list) / 1024.0, 3)
            stats["gpu_mem_util_pct"] = round(100.0 * sum(used_list) / max(sum(tot_list), 1.0), 1)
            stats["gpu_temp_c"] = round(max(temps), 1)
    except Exception:
        pass
    return stats


def _append_jsonl_and_csv(row: dict[str, Any], jsonl_path: Path, csv_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class RewardStatsTracker:
    """Stateful reward function wrapper that tracks detailed per-batch RL diagnostics."""

    def __init__(self, tokenizer, reward_config, num_generations: int, max_completion_length: int = 384):
        self.tokenizer = tokenizer
        self.reward_config = reward_config
        self.num_generations = max(1, num_generations)
        self.max_completion_length = max_completion_length
        self.total_generated_tokens = 0
        self.last_batch_stats: dict[str, float] = {}
        self.last_rewards: list[float] = []
        self.last_tok_lens: list[int] = []
        self.last_difficulties: list[int] = []
        self._last_call_time = time.perf_counter()

    def __call__(
        self,
        completions: Sequence[Any],
        numbers: Sequence[Sequence[int]],
        target: Sequence[int],
        **kwargs,
    ) -> list[float]:
        now = time.perf_counter()
        dt = max(now - self._last_call_time, 1e-6)
        self._last_call_time = now

        rewards: list[float] = []
        valid_count = 0
        correct_count = 0
        think_count = 0
        truncated_count = 0
        tok_lens: list[int] = []
        difficulties: list[int] = []
        diff_correct: dict[int, list[int]] = {}

        for comp, nums, tgt in zip(completions, numbers, target):
            if isinstance(comp, list):
                text = comp[-1]["content"] if comp and isinstance(comp[-1], dict) else str(comp)
            else:
                text = str(comp)
            res = score_completion(text, nums, tgt, self.reward_config)
            rewards.append(res.reward)
            valid_count += int(res.is_valid_expr and res.uses_exact_numbers)
            correct_count += int(res.is_correct)
            think_count += int(has_think_block(text))
            n_toks = len(self.tokenizer.encode(text, add_special_tokens=False))
            tok_lens.append(n_toks)
            if n_toks >= self.max_completion_length - 2:
                truncated_count += 1
            d = len(nums)
            difficulties.append(d)
            diff_correct.setdefault(d, []).append(int(res.is_correct))

        batch_tokens = sum(tok_lens)
        self.total_generated_tokens += batch_tokens
        self.last_rewards = list(rewards)
        self.last_tok_lens = list(tok_lens)
        self.last_difficulties = list(difficulties)

        # Group-level zero-variance reward rate (key diagnostic for GRPO advantage collapse)
        zero_var_groups = 0
        num_groups = max(1, len(rewards) // self.num_generations)
        for g in range(num_groups):
            grp = rewards[g * self.num_generations : (g + 1) * self.num_generations]
            if len(grp) <= 1 or statistics.pstdev(grp) == 0.0:
                zero_var_groups += 1

        n = max(len(rewards), 1)
        sorted_lens = sorted(tok_lens) if tok_lens else [0]
        p50 = sorted_lens[len(sorted_lens) // 2]
        p90 = sorted_lens[min(len(sorted_lens) - 1, int(0.9 * len(sorted_lens)))]
        self.last_batch_stats = {
            "mean_reward": round(sum(rewards) / n, 4),
            "correct_pct": round(100.0 * correct_count / n, 2),
            "valid_expr_pct": round(100.0 * valid_count / n, 2),
            "has_think_pct": round(100.0 * think_count / n, 2),
            "truncated_pct": round(100.0 * truncated_count / n, 2),
            "zero_var_group_pct": round(100.0 * zero_var_groups / num_groups, 2),
            "avg_completion_tokens": round(batch_tokens / n, 2),
            "p50_tokens": float(p50),
            "p90_tokens": float(p90),
            "max_tokens": float(sorted_lens[-1]),
            "mean_difficulty": round(sum(difficulties) / n, 2),
            "total_generated_tokens": self.total_generated_tokens,
            "gen_tokens_per_sec": round(batch_tokens / dt, 2),
        }
        for d, vals in diff_correct.items():
            self.last_batch_stats[f"train_acc_d{d}"] = round(100.0 * sum(vals) / len(vals), 2)
        return rewards

    @property
    def __name__(self) -> str:
        return "countdown_reward"


class MetricsAndEvalCallback(TrainerCallback):
    """Logs training metrics to JSONL/CSV and runs periodic held-out evaluation."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        reward_tracker: RewardStatsTracker,
        eval_examples: Sequence[CountdownExample],
        tokenizer,
        output_dir: Path,
    ):
        self.cfg = cfg
        self.reward_tracker = reward_tracker
        self.eval_examples = list(eval_examples)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.train_jsonl = output_dir / "train_metrics.jsonl"
        self.train_csv = output_dir / "train_metrics.csv"
        self.eval_jsonl = output_dir / "eval_metrics.jsonl"
        self.eval_csv = output_dir / "eval_metrics.csv"
        self.start_time = time.perf_counter()
        self._last_log_time = self.start_time
        self._last_eval_step = -1
        self._consecutive_zero_reward = 0
        self._wandb = None
        if cfg.wandb_project:
            try:
                import wandb
                if wandb.run is not None:
                    self._wandb = wandb
            except ImportError:
                pass

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs or state.global_step <= 0:
            return
        now = time.perf_counter()
        elapsed = round(now - self.start_time, 2)
        step_sec = round(max(now - self._last_log_time, 1e-3), 2)
        self._last_log_time = now
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        gpu = _query_gpu_stats()

        stats = self.reward_tracker.last_batch_stats
        row = {
            "step": int(state.global_step) + int(self.cfg.step_offset),
            "epoch": round(float(state.epoch or 0.0), 4),
            "elapsed_s": elapsed,
            "mean_reward": stats.get("mean_reward", logs.get("reward", 0.0)),
            "correct_pct": stats.get("correct_pct", 0.0),
            "valid_expr_pct": stats.get("valid_expr_pct", 0.0),
            "has_think_pct": stats.get("has_think_pct", 0.0),
            "truncated_pct": stats.get("truncated_pct", 0.0),
            "zero_var_group_pct": stats.get("zero_var_group_pct", 0.0),
            "avg_completion_tokens": stats.get("avg_completion_tokens", logs.get("completion_length", 0.0)),
            "p50_tokens": stats.get("p50_tokens", 0.0),
            "p90_tokens": stats.get("p90_tokens", 0.0),
            "max_tokens": stats.get("max_tokens", 0.0),
            "mean_difficulty": stats.get("mean_difficulty", 0.0),
            "total_generated_tokens": stats.get("total_generated_tokens", 0) * world_size,
            "gen_tokens_per_sec": round(stats.get("gen_tokens_per_sec", 0.0) * world_size, 2),
            "sec_per_step": step_sec,
            "steps_per_min": round(60.0 / max(step_sec, 0.1), 2),
            "policy_loss": round(float(logs.get("loss", 0.0)), 6),
            "kl_divergence": round(float(logs.get("kl", logs.get("kl_divergence", 0.0))), 6),
            "grad_norm": round(float(logs.get("grad_norm", 0.0)), 6),
            "learning_rate": float(logs.get("learning_rate", self.cfg.learning_rate)),
            "gpu_util_pct": gpu["gpu_util_pct"],
            "gpu_mem_used_gb": gpu["gpu_mem_used_gb"],
            "gpu_mem_total_gb": gpu["gpu_mem_total_gb"],
            "gpu_mem_util_pct": gpu["gpu_mem_util_pct"],
            "gpu_mem_allocated_gb": gpu["gpu_mem_allocated_gb"],
            "gpu_mem_reserved_gb": gpu["gpu_mem_reserved_gb"],
            "gpu_mem_peak_gb": gpu["gpu_mem_peak_gb"],
            "gpu_temp_c": gpu["gpu_temp_c"],
        }
        _append_jsonl_and_csv(row, self.train_jsonl, self.train_csv)
        if self._wandb is not None:
            wb_payload: dict[str, Any] = {
                "train/epoch": row["epoch"],
                "train/mean_reward": row["mean_reward"],
                "train/correct_pct": row["correct_pct"],
                "train/valid_expr_pct": row["valid_expr_pct"],
                "train/has_think_pct": row["has_think_pct"],
                "train/truncated_pct": row["truncated_pct"],
                "train/zero_var_group_pct": row["zero_var_group_pct"],
                "train/avg_completion_tokens": row["avg_completion_tokens"],
                "train/p50_tokens": row["p50_tokens"],
                "train/p90_tokens": row["p90_tokens"],
                "train/max_tokens": row["max_tokens"],
                "train/mean_difficulty": row["mean_difficulty"],
                "train/total_generated_tokens": row["total_generated_tokens"],
                "train/gen_tokens_per_sec": row["gen_tokens_per_sec"],
                "perf/sec_per_step": row["sec_per_step"],
                "perf/steps_per_min": row["steps_per_min"],
                "train/policy_loss": row["policy_loss"],
                "train/kl_divergence": row["kl_divergence"],
                "train/grad_norm": row["grad_norm"],
                "train/learning_rate": row["learning_rate"],
                "gpu/util_pct": row["gpu_util_pct"],
                "gpu/vram_used_gb": row["gpu_mem_used_gb"],
                "gpu/vram_total_gb": row["gpu_mem_total_gb"],
                "gpu/vram_util_pct": row["gpu_mem_util_pct"],
                "gpu/torch_allocated_gb": row["gpu_mem_allocated_gb"],
                "gpu/torch_reserved_gb": row["gpu_mem_reserved_gb"],
                "gpu/torch_peak_gb": row["gpu_mem_peak_gb"],
                "gpu/temp_c": row["gpu_temp_c"],
                "sys/elapsed_min": round(row["elapsed_s"] / 60.0, 3),
                **{f"gpu/{k}": v for k, v in gpu.items() if k.startswith("gpu0_") or k.startswith("gpu1_")},
                **{f"train/{k}": v for k, v in stats.items() if k.startswith("train_acc_d")},
            }
            if self.reward_tracker.last_tok_lens:
                wb_payload["dist/completion_tokens"] = self._wandb.Histogram(self.reward_tracker.last_tok_lens)
            if self.reward_tracker.last_rewards:
                wb_payload["dist/rewards"] = self._wandb.Histogram(self.reward_tracker.last_rewards)
            if self.reward_tracker.last_difficulties:
                wb_payload["dist/difficulty"] = self._wandb.Histogram(self.reward_tracker.last_difficulties)
            self._wandb.log(wb_payload, step=row["step"])

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(state.global_step)
        global_step = step + int(self.cfg.step_offset)
        elapsed_now = time.perf_counter() - self.start_time
        if self.reward_tracker.last_batch_stats.get("mean_reward", 0.0) == 0.0:
            self._consecutive_zero_reward += 1
        else:
            self._consecutive_zero_reward = 0
        if self._consecutive_zero_reward >= 10:
            print(
                f"[train] ABORTING: mean_reward has been 0.0 for {self._consecutive_zero_reward} consecutive steps "
                "(100% zero-variance collapse). Stopping early to save GPU quota.",
                flush=True,
            )
            control.should_training_stop = True
        if (
            self.cfg.max_wall_time_seconds is not None
            and elapsed_now >= self.cfg.max_wall_time_seconds
        ):
            print(
                f"[train] Reached graceful wall-time limit ({elapsed_now:.1f}s >= "
                f"{self.cfg.max_wall_time_seconds}s) at step {step}. Stopping training cleanly.",
                flush=True,
            )
            control.should_training_stop = True

        if (
            not state.is_world_process_zero
            or model is None
            or not self.eval_examples
            or self.cfg.eval_interval <= 0
            or step <= 0
            or step % self.cfg.eval_interval != 0
            or step == self._last_eval_step
        ):
            return control

        self._last_eval_step = step
        unwrapped = model.module if hasattr(model, "module") else model
        was_training = unwrapped.training
        unwrapped.eval()
        eval_res = evaluate_model(
            model=unwrapped,
            tokenizer=self.tokenizer,
            examples=self.eval_examples,
            reward_config=self.cfg.reward,
            max_new_tokens=min(self.cfg.max_completion_length, 256),
            batch_size=self.cfg.eval_batch_size or 16,
            pass_at_k=0,
            run_sampled=False,
            max_samples_to_save=4,
        )
        if was_training:
            unwrapped.train()

        row: dict[str, Any] = {
            "step": global_step,
            "elapsed_s": round(time.perf_counter() - self.start_time, 2),
            "overall_greedy_accuracy": eval_res["overall_greedy_accuracy"],
            "overall_greedy_valid_expr_rate": eval_res["overall_greedy_valid_expr_rate"],
            "avg_greedy_tokens": eval_res["avg_greedy_tokens"],
            "greedy_tokens_per_sec": eval_res["greedy_tokens_per_sec"],
        }
        for d_str, d_metrics in eval_res["by_difficulty"].items():
            row[f"acc_d{d_str}"] = d_metrics["greedy_accuracy"]
        _append_jsonl_and_csv(row, self.eval_jsonl, self.eval_csv)
        if self._wandb is not None:
            wb_eval = {
                "eval/overall_greedy_accuracy": row["overall_greedy_accuracy"],
                "eval/overall_greedy_valid_expr_rate": row["overall_greedy_valid_expr_rate"],
                "eval/avg_greedy_tokens": row["avg_greedy_tokens"],
                "eval/greedy_tokens_per_sec": row["greedy_tokens_per_sec"],
                "sys/elapsed_min": round(row["elapsed_s"] / 60.0, 3),
            }
            for d_str, d_metrics in eval_res["by_difficulty"].items():
                wb_eval[f"eval/acc_d{d_str}"] = d_metrics["greedy_accuracy"]
                wb_eval[f"eval/valid_d{d_str}"] = d_metrics["greedy_valid_expr_rate"]
                wb_eval[f"eval/tokens_d{d_str}"] = d_metrics["avg_greedy_tokens"]
            wb_eval["eval/epoch"] = round(float(state.epoch or 0.0), 4)
            self._wandb.log(wb_eval, step=global_step)
        print(
            f"[eval@step {global_step}] greedy_acc={eval_res['overall_greedy_accuracy']:.2%} "
            f"valid_expr={eval_res['overall_greedy_valid_expr_rate']:.2%}",
            flush=True,
        )
        return control


def _snapshot_lora_params(model) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().float().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _compute_param_delta(before: dict[str, torch.Tensor], model) -> float:
    total_l2 = 0.0
    for name, param in model.named_parameters():
        if name in before:
            diff = param.detach().float().cpu() - before[name]
            total_l2 += float(diff.norm().item() ** 2)
    return total_l2 ** 0.5


def build_grpo_config(cfg: ExperimentConfig, output_dir: Path) -> GRPOConfig:
    """Construct TRL GRPOConfig while safely filtering kwargs for TRL version compatibility."""
    sig_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    raw: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "learning_rate": cfg.learning_rate,
        "max_steps": cfg.max_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size or 2,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps or 8,
        "num_generations": cfg.num_generations,
        "max_prompt_length": cfg.max_prompt_length,
        "max_completion_length": cfg.max_completion_length,
        "beta": cfg.beta,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_grad_norm": cfg.max_grad_norm,
        "warmup_ratio": cfg.warmup_ratio,
        "weight_decay": cfg.weight_decay,
        "bf16": cfg.precision == "bf16",
        "fp16": cfg.precision == "fp16",
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "logging_steps": 1,
        "save_steps": cfg.save_interval,
        "save_total_limit": 3,
        "seed": cfg.seed,
        "report_to": "none",
        "remove_unused_columns": False,
        "ddp_find_unused_parameters": False,
    }
    if cfg.generation_batch_size is not None and "generation_batch_size" in sig_params:
        raw["generation_batch_size"] = cfg.generation_batch_size
    if cfg.use_liger_loss and "use_liger_kernel" in sig_params:
        raw["use_liger_kernel"] = True
    elif cfg.use_liger_loss and "use_liger_loss" in sig_params:
        raw["use_liger_loss"] = True
    filtered = {k: v for k, v in raw.items() if k in sig_params}
    return GRPOConfig(**filtered)


def run_training(
    cfg: ExperimentConfig,
    train_examples: Sequence[CountdownExample],
    eval_examples: Sequence[CountdownExample],
    resume_from_checkpoint: str | bool | None = None,
    verify_param_update: bool = False,
) -> dict[str, Any]:
    """Run GRPO training with LoRA and return summary diagnostics."""
    resolved, caps = resolve_runtime_settings(cfg)
    set_seed(resolved.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    out_dir = Path(resolved.output_dir)
    if _is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved.save(out_dir / "config.json")

    wandb_run_url = None
    wandb_mod = None
    if resolved.wandb_project and _is_main_process():
        try:
            import wandb
            wb_kwargs: dict[str, Any] = {
                "project": resolved.wandb_project,
                "name": resolved.wandb_run_name,
                "config": resolved.to_dict(),
                "reinit": "finish_previous",
            }
            if resolved.wandb_run_id:
                wb_kwargs["id"] = resolved.wandb_run_id
                wb_kwargs["resume"] = "allow"
            run = wandb.init(**wb_kwargs)
            wandb_mod = wandb
            wandb_run_url = getattr(run, "url", None)
            print(f"[train] W&B live dashboard: {wandb_run_url}", flush=True)
        except Exception as exc:
            print(f"[train] W&B disabled ({type(exc).__name__}: {exc})", flush=True)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(
        resolved.precision, torch.float16
    )

    print(
        f"[train] GPU: {caps.gpu_name} ({caps.vram_gib} GiB) | precision={resolved.precision} | "
        f"bs={resolved.per_device_train_batch_size}x{resolved.gradient_accumulation_steps} | "
        f"G={resolved.num_generations} | steps={resolved.max_steps}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(resolved.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path := resolved.model_name,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    # Keep KV cache enabled for fast generation; TRL/Transformers handles gradient checkpointing during backward
    model.generation_config.use_cache = True

    if resolved.init_lora_path:
        from peft import PeftModel
        print(f"[train] Loading initial LoRA weights from {resolved.init_lora_path}", flush=True)
        model = PeftModel.from_pretrained(model, str(resolved.init_lora_path), is_trainable=True)
        peft_config = None
    else:
        peft_config = LoraConfig(
            r=resolved.lora_rank,
            lora_alpha=resolved.lora_alpha,
            lora_dropout=resolved.lora_dropout,
            target_modules=list(resolved.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )

    train_ds = to_hf_dataset(train_examples)
    grpo_args = build_grpo_config(resolved, out_dir)
    reward_tracker = RewardStatsTracker(
        tokenizer=tokenizer,
        reward_config=resolved.reward,
        num_generations=resolved.num_generations,
        max_completion_length=resolved.max_completion_length,
    )
    callback = MetricsAndEvalCallback(
        cfg=resolved,
        reward_tracker=reward_tracker,
        eval_examples=eval_examples,
        tokenizer=tokenizer,
        output_dir=out_dir,
    )

    trainer_sig = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": grpo_args,
        "train_dataset": train_ds,
        "peft_config": peft_config,
        "callbacks": [callback],
    }
    if resolved.optimizer.lower() == "muon":
        # Attach LoRA first if needed so Muon receives the exact trainable LoRA 2D matrices
        if peft_config is not None:
            from peft import get_peft_model
            model = get_peft_model(model, peft_config)
            trainer_kwargs["model"] = model
            trainer_kwargs["peft_config"] = None
        trainable = [p for p in model.parameters() if p.requires_grad]
        muon_opt = MuonOptimizer(
            trainable,
            lr=resolved.learning_rate,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=resolved.weight_decay,
        )
        trainer_kwargs["optimizers"] = (muon_opt, None)
        if _is_main_process():
            print(f"[train] Using MuonOptimizer on {len(trainable)} trainable tensors (lr={resolved.learning_rate})", flush=True)
    if "reward_funcs" in trainer_sig:
        trainer_kwargs["reward_funcs"] = [reward_tracker]
    else:
        trainer_kwargs["reward_func"] = reward_tracker
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    if hasattr(trainer, "generation_config") and trainer.generation_config is not None:
        trainer.generation_config.use_cache = True

    total_params = sum(p.numel() for p in trainer.model.parameters())
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    model_stats = {
        "model/total_params": total_params,
        "model/trainable_params": trainable_params,
        "model/trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
    }
    print(f"[train] Model stats: {json.dumps(model_stats)}", flush=True)
    if wandb_mod is not None and wandb_mod.run is not None:
        wandb_mod.run.summary.update(model_stats)

    before_params = _snapshot_lora_params(trainer.model) if verify_param_update else None

    # Resolve automatic resume if requested
    resume_arg: str | bool | None = resume_from_checkpoint
    if resume_from_checkpoint == "auto":
        ckpt_root = out_dir / "checkpoints"
        ckpts = sorted(ckpt_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])) if ckpt_root.exists() else []
        resume_arg = str(ckpts[-1]) if ckpts else None

    t0 = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=resume_arg)
    elapsed = round(time.perf_counter() - t0, 2)

    final_lora_dir = out_dir / "checkpoints" / "final_lora"
    if _is_main_process():
        final_lora_dir.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_lora_dir))
        tokenizer.save_pretrained(str(final_lora_dir))

    param_delta = _compute_param_delta(before_params, trainer.model) if before_params is not None else None

    summary = {
        "global_step": int(trainer.state.global_step),
        "elapsed_seconds": elapsed,
        "train_loss": round(float(train_output.training_loss), 6),
        "total_generated_tokens": reward_tracker.total_generated_tokens,
        "final_lora_dir": str(final_lora_dir),
        "param_l2_delta": round(param_delta, 8) if param_delta is not None else None,
        "params_changed": bool(param_delta is not None and param_delta > 0.0) if param_delta is not None else None,
        "wandb_url": wandb_run_url,
    }
    if _is_main_process():
        if wandb_mod is not None:
            wandb_mod.finish()
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[train] Done in {elapsed}s | summary: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyZero with GRPO on Countdown.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--train-difficulty", type=int, default=3)
    parser.add_argument("--train-difficulties", type=int, nargs="+", default=None)
    parser.add_argument("--require-think-tags", action="store_true")
    parser.add_argument("--zero-shot-prompt", action="store_true")
    parser.add_argument("--use-liger-loss", action="store_true")
    parser.add_argument("--correct-think-bonus", type=float, default=0.0)
    parser.add_argument("--think-format-bonus", type=float, default=0.0)
    parser.add_argument("--format-only-reward", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--generation-batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto'")
    parser.add_argument("--verify-param-update", action="store_true")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-run-id", type=str, default=None)
    parser.add_argument("--init-lora-path", type=str, default=None)
    parser.add_argument("--step-offset", type=int, default=0)
    parser.add_argument("--max-wall-time-seconds", type=int, default=None)
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--eval-file", type=str, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig(
        model_name=args.model_name,
        train_difficulty=args.train_difficulty,
        train_size=args.train_size,
        eval_size=args.eval_size,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        lora_rank=args.lora_rank,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.generation_batch_size,
        use_liger_loss=args.use_liger_loss,
        zero_shot_prompt=args.zero_shot_prompt,
        seed=args.seed,
        output_dir=args.output_dir,
        init_lora_path=args.init_lora_path,
        step_offset=args.step_offset,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_run_id=args.wandb_run_id,
        max_wall_time_seconds=args.max_wall_time_seconds,
    )
    cfg.reward.require_think_tags = args.require_think_tags
    cfg.reward.format_only = args.format_only_reward
    cfg.reward.correct_think_length_bonus = args.correct_think_bonus
    cfg.reward.think_format_bonus = args.think_format_bonus

    train_diffs = tuple(args.train_difficulties) if args.train_difficulties else (args.train_difficulty,)
    if args.train_file and args.eval_file:
        train_ex = load_jsonl(args.train_file)
        eval_ex = load_jsonl(args.eval_file)
    else:
        train_ex, eval_ex = generate_train_eval_splits(
            train_size=cfg.train_size,
            eval_size=cfg.eval_size,
            train_difficulties=train_diffs,
            eval_difficulties=cfg.difficulties,
            seed=cfg.seed,
            zero_shot=cfg.zero_shot_prompt,
        )
        if _is_main_process():
            data_dir = Path(cfg.output_dir) / "data"
            save_jsonl(train_ex, data_dir / "train.jsonl")
            save_jsonl(eval_ex, data_dir / "eval.jsonl")

    run_training(
        cfg=cfg,
        train_examples=train_ex,
        eval_examples=eval_ex,
        resume_from_checkpoint=args.resume,
        verify_param_update=args.verify_param_update,
    )


if __name__ == "__main__":
    main()
