"""Unit tests for TinyZero reward function and Countdown dataset generator."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Allow running directly with `python -m unittest`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RewardConfig
from dataset import (
    generate_dataset,
    generate_train_eval_splits,
    load_jsonl,
    save_jsonl,
    verify_solvability,
)
from rewards import extract_answer, make_trl_reward_fn, safe_eval_expression, score_completion


class TestSafeEvalExpression(unittest.TestCase):
    def test_basic_arithmetic(self):
        res = safe_eval_expression("(7 - 3) * 10")
        self.assertTrue(res.valid)
        self.assertEqual(res.value, 40)
        self.assertEqual(res.numbers, (7, 3, 10))

    def test_exact_rational_arithmetic(self):
        # Classic 24-game fractional case: (5 - 1 / 5) * 5 = 24
        res = safe_eval_expression("(5 - 1 / 5) * 5")
        self.assertTrue(res.valid)
        self.assertEqual(res.value, 24)
        self.assertEqual(res.numbers, (5, 1, 5, 5))

        res2 = safe_eval_expression("(1 / 3 + 1 / 3 + 1 / 3) * 9")
        self.assertTrue(res2.valid)
        self.assertEqual(res2.value, 9)

    def test_division_by_zero(self):
        res = safe_eval_expression("10 / (5 - 5)")
        self.assertFalse(res.valid)
        self.assertEqual(res.error, "division_by_zero")

    def test_rejects_code_injection_and_disallowed_ops(self):
        bad_exprs = [
            "__import__('os').system('echo hi')",
            "eval('1+1')",
            "2 ** 3",
            "10 // 2",
            "10 % 3",
            "3.5 + 1.5",
            "-3 + 7",
            "x + 1",
            "(7 - 3) * 10 = 40",
            "",
            "   ",
            "((7 - 3)",
        ]
        for expr in bad_exprs:
            with self.subTest(expr=expr):
                self.assertFalse(safe_eval_expression(expr).valid)


class TestScoreCompletion(unittest.TestCase):
    def test_correct_completion(self):
        comp = "<think>\n7 - 3 = 4, 4 * 10 = 40\n</think>\n<answer>(7 - 3) * 10</answer>"
        r = score_completion(comp, [3, 7, 10], 40)
        self.assertEqual(r.reward, 1.0)
        self.assertTrue(r.is_correct)
        self.assertTrue(r.uses_exact_numbers)

    def test_valid_wrong_target(self):
        comp = "<think>try sum</think><answer>3 + 7 + 10</answer>"
        r = score_completion(comp, [3, 7, 10], 40)
        self.assertEqual(r.reward, 0.1)
        self.assertFalse(r.is_correct)
        self.assertTrue(r.is_valid_expr)
        self.assertTrue(r.uses_exact_numbers)

    def test_wrong_numbers_is_zero(self):
        # Missing a number
        r1 = score_completion("<answer>3 + 7</answer>", [3, 7, 10], 10)
        self.assertEqual(r1.reward, 0.0)
        self.assertFalse(r1.uses_exact_numbers)

        # Extra number
        r2 = score_completion("<answer>3 + 7 + 10 + 20</answer>", [3, 7, 10], 40)
        self.assertEqual(r2.reward, 0.0)

        # Duplicate number used wrong count
        r3 = score_completion("<answer>10 + 10 + 10 + 10</answer>", [10, 10, 5, 5], 40)
        self.assertEqual(r3.reward, 0.0)

        # Exact duplicate multiset works
        r4 = score_completion("<answer>(10 + 10) * (5 / 5)</answer>", [10, 10, 5, 5], 20)
        self.assertEqual(r4.reward, 1.0)

    def test_missing_or_malformed_answer(self):
        self.assertEqual(score_completion("7 - 3 = 4, 4 * 10 = 40", [3, 7, 10], 40).reward, 0.0)
        self.assertEqual(score_completion("<answer></answer>", [3, 7, 10], 40).reward, 0.0)
        self.assertEqual(score_completion("<answer>10 / (3 - 3)</answer>", [3, 3, 10], 40).reward, 0.0)

    def test_first_answer_tag_ignores_followup_problem(self):
        comp = (
            "7 - 3 = 4, 4 * 10 = 40.\n<answer>(7 - 3) * 10</answer>\n\n"
            "Now solve:\nNumbers: 1, 2, 3\nTarget: 6\n<answer>1 + 2 + 3</answer>"
        )
        self.assertEqual(extract_answer(comp), "(7 - 3) * 10")
        self.assertEqual(score_completion(comp, [3, 7, 10], 40).reward, 1.0)

    def test_configurable_rewards(self):
        rc = RewardConfig(correct=2.0, valid_wrong_target=0.25, invalid=-0.5, require_think_tags=True)
        self.assertEqual(score_completion("<answer>(7 - 3) * 10</answer>", [3, 7, 10], 40, rc).reward, -0.5)
        self.assertEqual(
            score_completion("7 - 3 = 4, and 4 * 10 = 40.\n<answer>(7 - 3) * 10</answer>", [3, 7, 10], 40, rc).reward,
            2.0,
        )
        self.assertEqual(
            score_completion("<think>try adding them all together</think><answer>3 + 7 + 10</answer>", [3, 7, 10], 40, rc).reward,
            0.25,
        )

    def test_correctness_gated_think_length_bonus(self):
        rc = RewardConfig(
            correct=1.0,
            valid_wrong_target=0.1,
            invalid=0.0,
            think_format_bonus=0.1,
            correct_think_length_bonus=0.25,
            target_think_chars=100,
        )
        # Wrong answer with reasoning gets think_format_bonus (0.2) but ZERO length bonus
        wrong = score_completion("a" * 500 + "</think><answer>3 + 7 + 10</answer>", [3, 7, 10], 40, rc)
        self.assertEqual(wrong.reward, 0.2)
        # Invalid answer gets 0.0 even with reasoning
        bad = score_completion("a" * 500 + "</think><answer>3 + 7</answer>", [3, 7, 10], 40, rc)
        self.assertEqual(bad.reward, 0.0)
        # Correct answer with long reasoning gets 1.0 + 0.1 + 0.25 = 1.35
        short_ok = score_completion("<answer>(7 - 3) * 10</answer>", [3, 7, 10], 40, rc)
        long_ok = score_completion("a" * 200 + "</think><answer>(7 - 3) * 10</answer>", [3, 7, 10], 40, rc)
        self.assertEqual(short_ok.reward, 1.0)
        self.assertEqual(long_ok.reward, 1.35)

    def test_trl_reward_wrapper(self):
        fn = make_trl_reward_fn()
        scores = fn(
            completions=[
                "<answer>(7 - 3) * 10</answer>",
                [{"role": "assistant", "content": "<answer>3 + 7 + 10</answer>"}],
                "no tags",
            ],
            numbers=[[3, 7, 10], [3, 7, 10], [3, 7, 10]],
            target=[40, 40, 40],
        )
        self.assertEqual(scores, [1.0, 0.1, 0.0])


class TestDataset(unittest.TestCase):
    def test_solvability_all_difficulties(self):
        ds = generate_dataset(num_examples=80, difficulties=(2, 3, 4, 5), seed=42)
        self.assertEqual(len(ds), 80)
        passed, total = verify_solvability(ds)
        self.assertEqual(passed, total)
        diffs = {ex.difficulty for ex in ds}
        self.assertEqual(diffs, {2, 3, 4, 5})

    def test_no_train_eval_overlap_and_determinism(self):
        tr1, ev1 = generate_train_eval_splits(
            train_size=200, eval_size=80, train_difficulties=(3,), eval_difficulties=(2, 3, 4, 5), seed=42
        )
        tr2, ev2 = generate_train_eval_splits(
            train_size=200, eval_size=80, train_difficulties=(3,), eval_difficulties=(2, 3, 4, 5), seed=42
        )
        self.assertEqual([e.key() for e in tr1], [e.key() for e in tr2])
        self.assertEqual([e.key() for e in ev1], [e.key() for e in ev2])
        self.assertFalse({e.key() for e in tr1} & {e.key() for e in ev1})

    def test_jsonl_roundtrip(self):
        ds = generate_dataset(num_examples=12, difficulties=(2, 3), seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.jsonl"
            save_jsonl(ds, p)
            loaded = load_jsonl(p)
            self.assertEqual(ds, loaded)


class TestMuonOptimizer(unittest.TestCase):
    def test_muon_step_on_lora_matrices(self):
        try:
            import torch
            from train import MuonOptimizer
        except ImportError:
            self.skipTest("torch/trl not installed locally")
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(16, 128))
        w_before = w.detach().clone()
        opt = MuonOptimizer([w], lr=1e-3, weight_decay=0.0)
        loss = (w ** 2).sum()
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(w).all())
        self.assertLess((w ** 2).sum().item(), (w_before ** 2).sum().item())


if __name__ == "__main__":
    unittest.main()
