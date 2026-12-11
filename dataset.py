"""Programmatic, guaranteed-solvable Countdown dataset generator."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

from rewards import safe_eval_expression, score_completion


@dataclass(frozen=True)
class CountdownExample:
    """A single Countdown arithmetic problem."""

    numbers: list[int]
    target: int
    difficulty: int
    solution: str
    prompt: str

    def key(self) -> tuple[tuple[int, ...], int]:
        return (tuple(sorted(self.numbers)), self.target)


def format_countdown_prompt(numbers: Sequence[int], target: int, zero_shot: bool = False) -> str:
    """Format a Countdown problem prompt suitable for a base LLM (no chat template)."""
    nums_str = ", ".join(str(n) for n in numbers)
    if zero_shot:
        return (
            "Using each of the given numbers exactly once with +, -, *, / and parentheses, "
            "write an arithmetic expression that equals the target.\n"
            "First reason step by step inside <think>...</think> tags (trying combinations and checking "
            "results), then put ONLY the final arithmetic expression inside <answer>...</answer> tags.\n\n"
            "Example:\n"
            "Numbers: 4, 6, 8, 2\n"
            "Target: 36\n"
            "<think>\n"
            "Let's try combining the larger numbers first.\n"
            "Attempt 1: 8 * 4 = 32, remaining 6 and 2. 6 - 2 = 4, and 32 + 4 = 36.\n"
            "Check numbers used: 8, 4, 6, 2 (each used once). Check value: (8 * 4) + (6 - 2) = 32 + 4 = 36.\n"
            "</think>\n"
            "<answer>(8 * 4) + (6 - 2)</answer>\n\n"
            "Now solve:\n"
            f"Numbers: {nums_str}\n"
            f"Target: {target}\n"
            "<think>\n"
        )
    return (
        "Using each of the given numbers exactly once with +, -, *, / and parentheses, "
        "write an arithmetic expression that equals the target.\n"
        "Show your work inside <think>...</think> tags and put ONLY the final arithmetic "
        "expression inside <answer>...</answer> tags.\n\n"
        "Example:\n"
        "Numbers: 3, 7, 10\n"
        "Target: 40\n"
        "<think>\n"
        "7 - 3 = 4, and 4 * 10 = 40.\n"
        "</think>\n"
        "<answer>(7 - 3) * 10</answer>\n\n"
        "Now solve:\n"
        f"Numbers: {nums_str}\n"
        f"Target: {target}\n"
        "<think>\n"
    )


def _build_random_expression(
    nums: list[int],
    rng: random.Random,
) -> tuple[str, Fraction] | None:
    """Combine all numbers in `nums` into a single random valid expression tree."""
    items: list[tuple[str, Fraction]] = [(str(n), Fraction(n, 1)) for n in nums]
    rng.shuffle(items)

    ops = ["+", "-", "*", "/"]
    while len(items) > 1:
        i = rng.randrange(len(items))
        expr_a, val_a = items.pop(i)
        j = rng.randrange(len(items))
        expr_b, val_b = items.pop(j)

        rng.shuffle(ops)
        combined = None
        for op in ops:
            if op == "+":
                val = val_a + val_b
                expr = f"({expr_a} + {expr_b})"
                combined = (expr, val)
                break
            elif op == "-":
                # Prefer non-negative intermediate values for cleaner arithmetic
                if val_a >= val_b:
                    combined = (f"({expr_a} - {expr_b})", val_a - val_b)
                else:
                    combined = (f"({expr_b} - {expr_a})", val_b - val_a)
                break
            elif op == "*":
                val = val_a * val_b
                if abs(val) <= 10000:
                    combined = (f"({expr_a} * {expr_b})", val)
                    break
            elif op == "/":
                if val_b != 0 and (val_a / val_b).denominator == 1:
                    combined = (f"({expr_a} / {expr_b})", val_a / val_b)
                    break
                if val_a != 0 and (val_b / val_a).denominator == 1:
                    combined = (f"({expr_b} / {expr_a})", val_b / val_a)
                    break
        if combined is None:
            return None
        items.append(combined)

    final_expr, final_val = items[0]
    # Strip redundant outermost parentheses
    if final_expr.startswith("(") and final_expr.endswith(")"):
        final_expr = final_expr[1:-1]
    return final_expr, final_val


def generate_example(
    difficulty: int,
    rng: random.Random,
    min_number: int = 1,
    max_number: int = 25,
    min_target: int = 1,
    max_target: int = 200,
    max_attempts: int = 500,
    zero_shot: bool = False,
) -> CountdownExample:
    """Generate a single guaranteed-solvable Countdown example of given difficulty."""
    if difficulty < 2:
        raise ValueError("difficulty must be >= 2")

    for _ in range(max_attempts):
        nums = [rng.randint(min_number, max_number) for _ in range(difficulty)]
        res = _build_random_expression(nums, rng)
        if res is None:
            continue
        expr, val = res
        if val.denominator != 1:
            continue
        target = val.numerator
        if not (min_target <= target <= max_target):
            continue
        # Double-check with our safe parser
        parsed = safe_eval_expression(expr)
        if not parsed.valid or parsed.value != Fraction(target, 1):
            continue
        return CountdownExample(
            numbers=nums,
            target=target,
            difficulty=difficulty,
            solution=expr,
            prompt=format_countdown_prompt(nums, target, zero_shot=zero_shot),
        )

    raise RuntimeError(f"Failed to generate solvable example for difficulty={difficulty}")


def generate_dataset(
    num_examples: int,
    difficulties: Sequence[int] = (2, 3, 4, 5),
    seed: int = 42,
    exclude_keys: set[tuple[tuple[int, ...], int]] | None = None,
    min_number: int = 1,
    max_number: int = 25,
    min_target: int = 1,
    max_target: int = 200,
    zero_shot: bool = False,
) -> list[CountdownExample]:
    """Generate a deduplicated dataset balanced across requested difficulties."""
    rng = random.Random(seed)
    seen: set[tuple[tuple[int, ...], int]] = set(exclude_keys or ())
    examples: list[CountdownExample] = []

    diff_list = list(difficulties)
    per_diff = num_examples // len(diff_list)
    remainder = num_examples % len(diff_list)

    for idx, diff in enumerate(diff_list):
        quota = per_diff + (1 if idx < remainder else 0)
        count = 0
        attempts = 0
        max_total_attempts = max(quota * 100, 5000)
        while count < quota:
            attempts += 1
            if attempts > max_total_attempts:
                raise RuntimeError(
                    f"Could not generate {quota} unique examples for difficulty={diff} "
                    f"(got {count}). Try widening max_number/max_target."
                )
            ex = generate_example(
                difficulty=diff,
                rng=rng,
                min_number=min_number,
                max_number=max_number,
                min_target=min_target,
                max_target=max_target,
                zero_shot=zero_shot,
            )
            key = ex.key()
            if key in seen:
                continue
            seen.add(key)
            examples.append(ex)
            count += 1

    rng.shuffle(examples)
    return examples


def generate_train_eval_splits(
    train_size: int = 5000,
    eval_size: int = 500,
    train_difficulties: Sequence[int] = (3,),
    eval_difficulties: Sequence[int] = (2, 3, 4, 5),
    seed: int = 42,
    min_number: int = 1,
    max_number: int = 25,
    min_target: int = 1,
    max_target: int = 200,
    zero_shot: bool = False,
) -> tuple[list[CountdownExample], list[CountdownExample]]:
    """Generate strictly non-overlapping eval and train datasets.

    Eval is generated first so held-out problems stay fixed even if train_size changes.
    """
    eval_examples = generate_dataset(
        num_examples=eval_size,
        difficulties=eval_difficulties,
        seed=seed + 1000,
        min_number=min_number,
        max_number=max_number,
        min_target=min_target,
        max_target=max_target,
        zero_shot=zero_shot,
    )
    eval_keys = {ex.key() for ex in eval_examples}

    train_examples = generate_dataset(
        num_examples=train_size,
        difficulties=train_difficulties,
        seed=seed,
        exclude_keys=eval_keys,
        min_number=min_number,
        max_number=max_number,
        min_target=min_target,
        max_target=max_target,
        zero_shot=zero_shot,
    )

    # Hard invariant: zero overlap between train and eval
    assert not ({ex.key() for ex in train_examples} & eval_keys), "Train/eval overlap detected!"
    return train_examples, eval_examples


def save_jsonl(examples: Sequence[CountdownExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex)) + "\n")


def load_jsonl(path: str | Path) -> list[CountdownExample]:
    examples: list[CountdownExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(CountdownExample(**json.loads(line)))
    return examples


def to_hf_dataset(examples: Sequence[CountdownExample]):
    """Convert CountdownExample list to a Hugging Face Dataset for TRL GRPOTrainer."""
    from datasets import Dataset

    return Dataset.from_list([asdict(ex) for ex in examples])


def verify_solvability(examples: Sequence[CountdownExample]) -> tuple[int, int]:
    """Verify every example's reference solution achieves reward 1.0."""
    passed = 0
    for ex in examples:
        fake_completion = f"<think>ok</think>\n<answer>{ex.solution}</answer>"
        if score_completion(fake_completion, ex.numbers, ex.target).is_correct:
            passed += 1
    return passed, len(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Countdown train/eval datasets.")
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--train-difficulties", type=int, nargs="+", default=[3])
    parser.add_argument("--eval-difficulties", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/data")
    args = parser.parse_args()

    train_ex, eval_ex = generate_train_eval_splits(
        train_size=args.train_size,
        eval_size=args.eval_size,
        train_difficulties=args.train_difficulties,
        eval_difficulties=args.eval_difficulties,
        seed=args.seed,
    )
    out = Path(args.out_dir)
    save_jsonl(train_ex, out / "train.jsonl")
    save_jsonl(eval_ex, out / "eval.jsonl")

    tr_ok, tr_n = verify_solvability(train_ex)
    ev_ok, ev_n = verify_solvability(eval_ex)
    print(f"Saved {tr_n} train ({tr_ok}/{tr_n} solvable) and {ev_n} eval ({ev_ok}/{ev_n} solvable) to {out}")


if __name__ == "__main__":
    main()
