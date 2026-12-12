"""Centralized configuration and GPU auto-detection for TinyZero."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RewardConfig:
    """Configurable reward weights for the Countdown task."""

    correct: float = 1.0
    valid_wrong_target: float = 0.1
    format_only: float = 0.0
    invalid: float = 0.0
    require_think_tags: bool = False
    think_format_bonus: float = 0.0
    correct_think_length_bonus: float = 0.0
    target_think_chars: int = 400


@dataclass
class GPUCapabilities:
    """Detected hardware capabilities and recommended memory settings."""

    device: str = "cpu"
    gpu_name: str = "CPU"
    vram_gib: float = 0.0
    compute_capability: str = "0.0"
    bf16_supported: bool = False
    precision: str = "fp32"
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    eval_batch_size: int = 8
    gradient_checkpointing: bool = True
    use_unsloth: bool = False


@dataclass
class ExperimentConfig:
    """All configurable hyperparameters for TinyZero GRPO experiments."""

    # Model & LoRA
    model_name: str = "Qwen/Qwen3-1.7B-Base"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    use_unsloth: bool = False

    # GRPO training
    optimizer: str = "adamw"  # "adamw" or "muon"
    learning_rate: float = 5e-6
    num_generations: int = 8
    max_prompt_length: int = 256
    max_completion_length: int = 512
    max_steps: int = 500
    eval_interval: int = 25
    save_interval: int = 50
    beta: float = 0.04  # KL penalty coefficient
    temperature: float = 0.8
    top_p: float = 0.95
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01

    # Batching & memory (None -> auto-configured from GPU)
    per_device_train_batch_size: int | None = None
    gradient_accumulation_steps: int | None = None
    generation_batch_size: int | None = None
    eval_batch_size: int | None = None
    gradient_checkpointing: bool = True
    use_liger_loss: bool = False
    precision: str = "auto"  # "auto", "bf16", "fp16", "fp32"

    # Dataset
    train_size: int = 5000
    eval_size: int = 500
    difficulties: tuple[int, ...] = (2, 3, 4, 5)
    train_difficulty: int | None = None  # None -> auto-select from baseline (10-30% pass@8)
    zero_shot_prompt: bool = False
    min_number: int = 1
    max_number: int = 25
    min_target: int = 1
    max_target: int = 200
    seed: int = 42

    # Evaluation
    pass_at_k: int = 8
    baseline_eval_per_difficulty: int = 64

    # Reward
    reward: RewardConfig = field(default_factory=RewardConfig)

    # Paths & optional live logging
    output_dir: str = "results"
    checkpoint_dir: str = "results/checkpoints"
    init_lora_path: str | None = None
    step_offset: int = 0
    wandb_project: str | None = None
    wandb_run_name: str | None = None
    wandb_run_id: str | None = None
    max_wall_time_seconds: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "reward" in data and isinstance(data["reward"], dict):
            data["reward"] = RewardConfig(**data["reward"])
        if "difficulties" in data:
            data["difficulties"] = tuple(data["difficulties"])
        if "lora_target_modules" in data:
            data["lora_target_modules"] = tuple(data["lora_target_modules"])
        return cls(**data)


def detect_gpu_capabilities(prefer_unsloth: bool = False) -> GPUCapabilities:
    """Detect GPU specs and choose safe precision & memory settings."""
    try:
        import torch
    except ImportError:
        return GPUCapabilities()

    if not torch.cuda.is_available():
        return GPUCapabilities()

    props = torch.cuda.get_device_properties(0)
    vram_gib = round(props.total_memory / (1024**3), 2)
    cc = f"{props.major}.{props.minor}"
    # Ampere (8.0+) has native BF16; Turing (7.5, e.g. T4) should use FP16.
    bf16_supported = bool(props.major >= 8 and torch.cuda.is_bf16_supported())
    precision = "bf16" if bf16_supported else "fp16"

    # Memory-aware batch sizing (per_device_train_batch_size must be compatible
    # with num_generations in TRL GRPOTrainer; TRL's generation_batch_size is
    # controlled separately or derived from batch_size * grad_accum).
    if vram_gib >= 38.0:  # A100 40GB / 80GB, H100
        batch_size = 8
        grad_accum = 2
        eval_bs = 32
        grad_ckpt = False
    elif vram_gib >= 20.0:  # L4 24GB, A10G, 3090/4090
        batch_size = 4
        grad_accum = 4
        eval_bs = 16
        grad_ckpt = True
    else:  # T4 16GB, P100 16GB
        batch_size = 2
        grad_accum = 8
        eval_bs = 8
        grad_ckpt = True

    unsloth_ok = False
    if prefer_unsloth:
        try:
            import unsloth  # noqa: F401
            unsloth_ok = True
        except Exception:
            unsloth_ok = False

    return GPUCapabilities(
        device="cuda",
        gpu_name=props.name,
        vram_gib=vram_gib,
        compute_capability=cc,
        bf16_supported=bf16_supported,
        precision=precision,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        eval_batch_size=eval_bs,
        gradient_checkpointing=grad_ckpt,
        use_unsloth=unsloth_ok,
    )


def resolve_runtime_settings(cfg: ExperimentConfig) -> tuple[ExperimentConfig, GPUCapabilities]:
    """Fill auto-detected hardware defaults into a copy of ExperimentConfig."""
    caps = detect_gpu_capabilities(prefer_unsloth=cfg.use_unsloth)
    resolved = ExperimentConfig.load_from_dict(cfg.to_dict()) if hasattr(ExperimentConfig, "load_from_dict") else ExperimentConfig(**{
        **cfg.to_dict(),
        "reward": RewardConfig(**asdict(cfg.reward)),
        "difficulties": tuple(cfg.difficulties),
        "lora_target_modules": tuple(cfg.lora_target_modules),
    })

    if resolved.precision == "auto":
        resolved.precision = caps.precision
    if resolved.per_device_train_batch_size is None:
        resolved.per_device_train_batch_size = caps.per_device_train_batch_size
    if resolved.gradient_accumulation_steps is None:
        resolved.gradient_accumulation_steps = caps.gradient_accumulation_steps
    if resolved.eval_batch_size is None:
        resolved.eval_batch_size = caps.eval_batch_size
    resolved.gradient_checkpointing = resolved.gradient_checkpointing or caps.gradient_checkpointing
    resolved.use_unsloth = caps.use_unsloth
    return resolved, caps
