"""Baseline and post-training evaluation for TinyZero Countdown."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ExperimentConfig, RewardConfig, resolve_runtime_settings
from dataset import CountdownExample, generate_dataset, load_jsonl
from rewards import score_completion


def load_model_and_tokenizer(
    model_name: str,
    precision: str = "fp16",
    lora_path: str | Path | None = None,
):
    """Load base model (and optional LoRA adapter) with left-padded tokenizer."""
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    dtype = dtype_map.get(precision, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if lora_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_path))

    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_batched(
    model,
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 512,
    batch_size: int = 8,
    do_sample: bool = False,
    num_return_sequences: int = 1,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> tuple[list[list[str]], list[int], float]:
    """Generate completions in batches, returning grouped texts, token counts, and elapsed seconds."""
    grouped_completions: list[list[str]] = []
    token_counts: list[int] = []
    t0 = time.perf_counter()

    # Keep total sequences per forward pass bounded when num_return_sequences > 1
    eff_bs = max(1, batch_size // max(1, num_return_sequences)) if num_return_sequences > 1 else batch_size

    device = next(model.parameters()).device
    for start in range(0, len(prompts), eff_bs):
        batch_prompts = list(prompts[start : start + eff_bs])
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": num_return_sequences,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "stop_strings": ["</answer>"],
            "tokenizer": tokenizer,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        try:
            outputs = model.generate(**inputs, **gen_kwargs)
        except TypeError:
            # Fallback if a transformers version doesn't accept stop_strings
            gen_kwargs.pop("stop_strings", None)
            gen_kwargs.pop("tokenizer", None)
            outputs = model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[:, prompt_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for i in range(len(batch_prompts)):
            chunk = decoded[i * num_return_sequences : (i + 1) * num_return_sequences]
            grouped_completions.append(chunk)
            for j in range(num_return_sequences):
                seq = new_tokens[i * num_return_sequences + j]
                n_tok = int((seq != tokenizer.pad_token_id).sum().item())
                token_counts.append(n_tok)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return grouped_completions, token_counts, elapsed


def select_training_difficulty(
    by_difficulty: dict[int, dict[str, Any]],
    low: float = 0.10,
    high: float = 0.30,
) -> tuple[int | None, str]:
    """Select difficulty with sampled pass@k in [10%, 30%], or flag if near zero everywhere."""
    if not by_difficulty:
        return None, "no_difficulties_evaluated"

    rates = {d: m.get("pass_at_k", m.get("greedy_accuracy", 0.0)) for d, m in by_difficulty.items()}
    max_rate = max(rates.values())
    if max_rate < 0.02:
        return None, (
            "WARNING: Accuracy is near zero (<2%) at every difficulty level! "
            "Check prompting, model loading, or generation settings before launching full GRPO training."
        )

    in_band = [d for d, r in rates.items() if low <= r <= high]
    if in_band:
        # Prefer the difficulty closest to 20%
        chosen = min(in_band, key=lambda d: abs(rates[d] - 0.20))
        return chosen, f"Selected difficulty={chosen} (pass@k={rates[chosen]:.1%}, within target 10%-30% band)."

    # Otherwise pick closest to the 10%-30% band
    chosen = min(rates.keys(), key=lambda d: abs(rates[d] - 0.20))
    return chosen, (
        f"No difficulty fell strictly inside 10%-30%; selected closest difficulty={chosen} "
        f"(pass@k={rates[chosen]:.1%})."
    )


def evaluate_model(
    model,
    tokenizer,
    examples: Sequence[CountdownExample],
    reward_config: RewardConfig | None = None,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    pass_at_k: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    run_sampled: bool = True,
    max_samples_to_save: int = 12,
) -> dict[str, Any]:
    """Evaluate greedy accuracy, sampled pass@k, valid expression rate, length, and throughput."""
    rc = reward_config or RewardConfig()
    prompts = [ex.prompt for ex in examples]

    # 1) Greedy evaluation
    greedy_comps, greedy_toks, greedy_sec = generate_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        do_sample=False,
        num_return_sequences=1,
    )

    # 2) Sampled pass@k evaluation
    if run_sampled and pass_at_k > 0:
        sampled_comps, sampled_toks, sampled_sec = generate_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            do_sample=True,
            num_return_sequences=pass_at_k,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        sampled_comps, sampled_toks, sampled_sec = [], [], 0.0

    # Aggregate per-difficulty metrics
    diff_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    representative: list[dict[str, Any]] = []

    total_greedy_correct = 0
    total_greedy_valid = 0
    total_pass_k = 0
    total_sampled_valid = 0
    total_sampled_count = 0

    for idx, ex in enumerate(examples):
        g_text = greedy_comps[idx][0]
        g_score = score_completion(g_text, ex.numbers, ex.target, rc)
        total_greedy_correct += int(g_score.is_correct)
        total_greedy_valid += int(g_score.is_valid_expr and g_score.uses_exact_numbers)

        pass_hit = False
        s_valid_cnt = 0
        if run_sampled and sampled_comps:
            s_scores = [score_completion(c, ex.numbers, ex.target, rc) for c in sampled_comps[idx]]
            pass_hit = any(s.is_correct for s in s_scores)
            s_valid_cnt = sum(int(s.is_valid_expr and s.uses_exact_numbers) for s in s_scores)
            total_pass_k += int(pass_hit)
            total_sampled_valid += s_valid_cnt
            total_sampled_count += len(s_scores)

        diff_buckets[ex.difficulty].append(
            {
                "greedy_correct": int(g_score.is_correct),
                "greedy_valid": int(g_score.is_valid_expr and g_score.uses_exact_numbers),
                "pass_hit": int(pass_hit),
                "sampled_valid_rate": (s_valid_cnt / pass_at_k) if (run_sampled and pass_at_k > 0) else 0.0,
                "greedy_tokens": greedy_toks[idx],
            }
        )

        if len(representative) < max_samples_to_save:
            representative.append(
                {
                    "difficulty": ex.difficulty,
                    "numbers": ex.numbers,
                    "target": ex.target,
                    "reference_solution": ex.solution,
                    "greedy_completion": g_text,
                    "greedy_reward": g_score.reward,
                    "greedy_reason": g_score.reason,
                    "extracted_expr": g_score.extracted_expr,
                    "computed_value": g_score.computed_value,
                    "pass_at_k_hit": pass_hit if run_sampled else None,
                }
            )

    n = max(len(examples), 1)
    by_difficulty: dict[int, dict[str, Any]] = {}
    for diff in sorted(diff_buckets.keys()):
        rows = diff_buckets[diff]
        m = len(rows)
        entry: dict[str, Any] = {
            "count": m,
            "greedy_accuracy": round(sum(r["greedy_correct"] for r in rows) / m, 4),
            "greedy_valid_expr_rate": round(sum(r["greedy_valid"] for r in rows) / m, 4),
            "avg_greedy_tokens": round(sum(r["greedy_tokens"] for r in rows) / m, 2),
        }
        if run_sampled and pass_at_k > 0:
            entry["pass_at_k"] = round(sum(r["pass_hit"] for r in rows) / m, 4)
            entry["sampled_valid_expr_rate"] = round(sum(r["sampled_valid_rate"] for r in rows) / m, 4)
        by_difficulty[diff] = entry

    recommended_diff, recommendation_note = select_training_difficulty(by_difficulty)

    total_tokens = sum(greedy_toks) + sum(sampled_toks)
    total_sec = greedy_sec + sampled_sec

    summary: dict[str, Any] = {
        "num_examples": len(examples),
        "pass_at_k_n": pass_at_k if run_sampled else 0,
        "overall_greedy_accuracy": round(total_greedy_correct / n, 4),
        "overall_greedy_valid_expr_rate": round(total_greedy_valid / n, 4),
        "overall_pass_at_k": round(total_pass_k / n, 4) if run_sampled else None,
        "overall_sampled_valid_expr_rate": (
            round(total_sampled_valid / max(total_sampled_count, 1), 4) if run_sampled else None
        ),
        "avg_greedy_tokens": round(sum(greedy_toks) / max(len(greedy_toks), 1), 2),
        "avg_sampled_tokens": round(sum(sampled_toks) / max(len(sampled_toks), 1), 2) if sampled_toks else None,
        "greedy_tokens_per_sec": round(sum(greedy_toks) / greedy_sec, 2),
        "sampled_tokens_per_sec": round(sum(sampled_toks) / sampled_sec, 2) if sampled_sec > 0 else None,
        "overall_tokens_per_sec": round(total_tokens / max(total_sec, 1e-6), 2),
        "elapsed_seconds": round(total_sec, 2),
        "by_difficulty": {str(k): v for k, v in by_difficulty.items()},
        "recommended_train_difficulty": recommended_diff,
        "recommendation_note": recommendation_note,
        "representative_responses": representative,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TinyZero model on Countdown.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--eval-file", type=str, default=None)
    parser.add_argument("--per-difficulty", type=int, default=32)
    parser.add_argument("--difficulties", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--pass-at-k", type=int, default=8)
    parser.add_argument("--no-sampled", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results/baseline_eval.json")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        model_name=args.model_name,
        difficulties=tuple(args.difficulties),
        max_completion_length=args.max_new_tokens,
        pass_at_k=args.pass_at_k,
        seed=args.seed,
    )
    resolved, caps = resolve_runtime_settings(cfg)
    bs = args.batch_size or resolved.eval_batch_size or 8

    print(f"[eval] Hardware: {caps.gpu_name} ({caps.vram_gib} GiB, precision={resolved.precision})")
    if args.eval_file:
        examples = load_jsonl(args.eval_file)
    else:
        examples = generate_dataset(
            num_examples=args.per_difficulty * len(args.difficulties),
            difficulties=args.difficulties,
            seed=args.seed + 1000,
        )

    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name,
        precision=resolved.precision,
        lora_path=args.lora_path,
    )

    results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        reward_config=resolved.reward,
        max_new_tokens=args.max_new_tokens,
        batch_size=bs,
        pass_at_k=args.pass_at_k,
        run_sampled=not args.no_sampled,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] Saved results to {out_path}")
    print(f"[eval] Overall greedy acc: {results['overall_greedy_accuracy']:.2%} | pass@{args.pass_at_k}: {results['overall_pass_at_k']}")
    print(f"[eval] {results['recommendation_note']}")


if __name__ == "__main__":
    main()
