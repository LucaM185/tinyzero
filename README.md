# TinyZero — Minimal LLM Reinforcement Learning Experiment

Minimal, modular reproduction of [TinyZero](https://github.com/Jiayi-Pan/TinyZero) using `Qwen/Qwen3-1.7B-Base` and TRL's `GRPOTrainer` with LoRA on the **Countdown** arithmetic task.

- **Pure RL**: No supervised fine-tuning or human-generated reasoning traces.
- **Deterministic safe reward**: Exact rational arithmetic via Python `ast` + `fractions.Fraction` (no `eval()`).
- **Single-GPU friendly**: Auto-detects GPU precision (BF16 on Ampere+, FP16 on Turing/T4) and memory settings.

## Project Structure

```text
tinyzero/
├── config.py          # Centralized ExperimentConfig + GPU auto-detection
├── dataset.py         # Guaranteed-solvable Countdown generator (no train/eval overlap)
├── rewards.py         # Safe AST + Fraction parser and configurable reward function
├── evaluate.py        # Greedy + sampled pass@k evaluation and difficulty auto-selection
├── train.py           # TRL GRPOTrainer + LoRA + JSONL/CSV metrics & checkpointing
├── visualize.py       # Generates all 6 learning curve & diagnostic plots
├── tests/             # Unit tests for rewards and dataset solvability
├── experiment.ipynb   # 10-section experiment orchestration notebook
├── requirements.txt
└── results/           # Metrics (JSONL/CSV), eval summaries, and plots
```

## Quick Start (CLI)

```bash
pip install -r requirements.txt

# 1. Run unit tests
python -m unittest discover -s tests -v

# 2. Generate datasets
python dataset.py --train-size 5000 --eval-size 500 --train-difficulties 3 --out-dir results/data

# 3. Baseline evaluation across difficulties 2, 3, 4, 5
python evaluate.py --per-difficulty 64 --pass-at-k 8 --output results/baseline_eval.json

# 4. 5-step smoke test (recommended before full 500-step run)
python train.py --max-steps 5 --eval-interval 5 --train-size 128 --eval-size 32 --verify-param-update

# 5. Full GRPO training (supports --resume auto)
python train.py --max-steps 500 --eval-interval 25 --train-difficulty 3

# 6. Final evaluation & plots
python evaluate.py --lora-path results/checkpoints/final_lora --eval-file results/data/eval.jsonl --output results/final_eval.json
python visualize.py --results-dir results
```

Or open `experiment.ipynb` to run all 10 sections interactively.
