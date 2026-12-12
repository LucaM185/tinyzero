"""Deterministic, safe arithmetic parser and reward function for Countdown."""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

from config import RewardConfig

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


@dataclass(frozen=True)
class ParseResult:
    """Result of safely parsing and evaluating an arithmetic expression."""

    valid: bool
    value: Fraction | None = None
    numbers: tuple[int, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class ScoreResult:
    """Detailed deterministic score for a single model completion."""

    reward: float
    is_valid_format: bool
    is_valid_expr: bool
    uses_exact_numbers: bool
    is_correct: bool
    extracted_expr: str | None
    computed_value: str | None
    reason: str


def extract_answer(text: str) -> str | None:
    """Extract the arithmetic expression from the first <answer>...</answer> tag.

    Base models prompted with a 1-shot example often continue generating a
    second synthetic problem ('Now solve: ...') after finishing their first
    <answer>...</answer>. Truncating before any 'Now solve:' and taking the
    first <answer> tag ensures we score the model's actual answer rather than
    a hallucinated follow-up problem.
    """
    cut = text.find("\nNow solve:")
    scoped = text[:cut] if cut >= 0 else text
    matches = _ANSWER_RE.findall(scoped)
    if not matches:
        return None
    expr = matches[0].strip()
    return expr if expr else None


def extract_think_text(text: str) -> str | None:
    """Extract reasoning text before <answer> (handling </think> or stripped special tokens).

    Note: In Qwen3 tokenizers, <think> and </think> are special tokens that
    `skip_special_tokens=True` strips during decoding. Therefore, if explicit
    </think> is absent, we extract the non-empty reasoning text preceding the
    first <answer> tag.
    """
    m = _THINK_RE.search(text)
    if m:
        content = m.group(1).strip()
        return content if content else None
    end_idx = text.lower().find("</think>")
    if end_idx > 0:
        content = text[:end_idx].replace("<think>", "").strip()
        return content if content else None
    ans_idx = text.lower().find("<answer>")
    if ans_idx > 0:
        content = text[:ans_idx].replace("<think>", "").replace("</think>", "").strip()
        return content if content else None
    return None


def has_think_block(text: str) -> bool:
    """Return True if meaningful reasoning text (>= 20 chars) precedes <answer>."""
    think = extract_think_text(text)
    return think is not None and len(think) >= 20


def safe_eval_expression(expr: str) -> ParseResult:
    """Safely parse and evaluate an arithmetic expression with exact rationals.

    Supports +, -, *, / and parentheses over non-negative integer literals.
    Rejects Python eval(), names, function calls, floats, unary ops, power, etc.
    """
    expr = expr.strip()
    if not expr:
        return ParseResult(valid=False, error="empty_expression")

    # Quick character allowlist before AST parsing
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        return ParseResult(valid=False, error="disallowed_characters")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return ParseResult(valid=False, error="syntax_error")

    used_numbers: list[int] = []

    def _eval(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("non_integer_constant")
            if node.value < 0:
                raise ValueError("negative_constant")
            used_numbers.append(node.value)
            return Fraction(node.value, 1)
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError("disallowed_operator")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division_by_zero")
                return left / right
        raise ValueError(f"disallowed_node:{type(node).__name__}")

    try:
        value = _eval(tree)
    except ZeroDivisionError:
        return ParseResult(valid=False, error="division_by_zero")
    except (ValueError, RecursionError) as exc:
        return ParseResult(valid=False, error=str(exc))

    return ParseResult(valid=True, value=value, numbers=tuple(used_numbers))


def score_completion(
    completion: str,
    numbers: Sequence[int],
    target: int,
    reward_config: RewardConfig | None = None,
) -> ScoreResult:
    """Compute the deterministic Countdown reward for one completion.

    Reward tiers (configurable via RewardConfig):
      - 1.0: valid expression using every supplied number exactly once AND equals target.
      - 0.1: valid expression using every supplied number exactly once, wrong target.
      - 0.0: malformed response, invalid expression, division by zero, or wrong numbers.
    """
    rc = reward_config or RewardConfig()

    if rc.require_think_tags and not has_think_block(completion):
        return ScoreResult(
            reward=rc.invalid,
            is_valid_format=False,
            is_valid_expr=False,
            uses_exact_numbers=False,
            is_correct=False,
            extracted_expr=None,
            computed_value=None,
            reason="missing_think_tags",
        )

    expr = extract_answer(completion)
    if expr is None:
        return ScoreResult(
            reward=rc.invalid,
            is_valid_format=False,
            is_valid_expr=False,
            uses_exact_numbers=False,
            is_correct=False,
            extracted_expr=None,
            computed_value=None,
            reason="missing_answer_tags",
        )

    parsed = safe_eval_expression(expr)
    if not parsed.valid or parsed.value is None:
        return ScoreResult(
            reward=rc.invalid,
            is_valid_format=True,
            is_valid_expr=False,
            uses_exact_numbers=False,
            is_correct=False,
            extracted_expr=expr,
            computed_value=None,
            reason=parsed.error,
        )

    uses_exact = Counter(parsed.numbers) == Counter(int(n) for n in numbers)
    val_str = str(parsed.value.numerator) if parsed.value.denominator == 1 else str(parsed.value)

    if not uses_exact:
        return ScoreResult(
            reward=rc.format_only if rc.format_only > 0.0 else rc.invalid,
            is_valid_format=True,
            is_valid_expr=True,
            uses_exact_numbers=False,
            is_correct=False,
            extracted_expr=expr,
            computed_value=val_str,
            reason="wrong_numbers",
        )

    think_text = extract_think_text(completion)
    has_reasoning = think_text is not None and len(think_text) >= 10
    think_bonus = rc.think_format_bonus if has_reasoning else 0.0

    if parsed.value == Fraction(int(target), 1):
        reward = rc.correct + think_bonus
        if rc.correct_think_length_bonus > 0.0 and think_text:
            scale = min(len(think_text) / max(rc.target_think_chars, 1), 1.0)
            reward += rc.correct_think_length_bonus * scale
        reward = round(reward, 4)
        return ScoreResult(
            reward=reward,
            is_valid_format=True,
            is_valid_expr=True,
            uses_exact_numbers=True,
            is_correct=True,
            extracted_expr=expr,
            computed_value=val_str,
            reason="correct",
        )

    return ScoreResult(
        reward=round(rc.valid_wrong_target + think_bonus, 4),
        is_valid_format=True,
        is_valid_expr=True,
        uses_exact_numbers=True,
        is_correct=False,
        extracted_expr=expr,
        computed_value=val_str,
        reason="wrong_target",
    )


def make_trl_reward_fn(reward_config: RewardConfig | None = None) -> Callable[..., list[float]]:
    """Build a reward function compatible with TRL's GRPOTrainer."""
    rc = reward_config or RewardConfig()

    def countdown_reward(
        completions: Sequence[str],
        numbers: Sequence[Sequence[int]],
        target: Sequence[int],
        **kwargs,
    ) -> list[float]:
        rewards: list[float] = []
        for comp, nums, tgt in zip(completions, numbers, target):
            # Support both plain-string completions and chat-style message lists
            if isinstance(comp, list):
                text = comp[-1]["content"] if comp and isinstance(comp[-1], dict) else str(comp)
            else:
                text = str(comp)
            rewards.append(score_completion(text, nums, tgt, rc).reward)
        return rewards

    countdown_reward.__name__ = "countdown_reward"
    return countdown_reward
