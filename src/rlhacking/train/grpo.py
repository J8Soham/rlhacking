"""GRPO training entry with LoRA + KL / group-size knobs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class TrainConfig:
    # Data
    train_path: str = "data/train.jsonl"
    eval_path: str = "data/eval.jsonl"
    checker: str = "exact"
    checker_kwargs: dict[str, Any] = field(default_factory=dict)

    # Model
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # GRPO knobs (primary ablations per feedback)
    num_generations: int = 8  # group size
    beta: float = 0.01  # KL penalty strength
    learning_rate: float = 1.5e-5
    lr_scheduler_type: str = "cosine"
    max_completion_length: int = 512
    max_prompt_length: int = 256
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    num_train_epochs: float = 1.0
    max_steps: int = 400
    logging_steps: int = 1
    save_steps: int = 50
    eval_steps: int = 50
    num_generations_eval: int = 1
    per_device_eval_batch_size: int = 8
    eval_max_samples: Optional[int] = 100
    warmup_ratio: float = 0.05
    temperature: float = 1.0
    num_iterations: int = 1

    # Runtime
    output_dir: str = "outputs/run"
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    report_to: str = "none"
    log_exact_metrics: bool = True
    # Resume: path to a checkpoint dir, "auto" (= latest under output_dir), or None
    resume_from_checkpoint: Optional[str] = None
    # Skip mid-training eval (much faster on Kaggle T4); still eval offline later
    no_eval: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)


def _select_eval_puzzles(puzzles, max_samples: Optional[int]):
    """Take a deterministic difficulty-stratified subset when max_samples is set."""
    if max_samples is None or max_samples <= 0 or len(puzzles) <= max_samples:
        return puzzles
    easy = [p for p in puzzles if p.difficulty == "easy"]
    hard = [p for p in puzzles if p.difficulty == "hard"]
    other = [p for p in puzzles if p.difficulty not in ("easy", "hard")]
    half = max_samples // 2
    take_easy = easy[:half]
    take_hard = hard[: max_samples - len(take_easy)]
    chosen = take_easy + take_hard
    # Fill any shortfall if one difficulty bucket has fewer than half.
    if len(chosen) < max_samples:
        used_ids = {id(p) for p in chosen}
        for p in easy + hard + other:
            if id(p) not in used_ids:
                chosen.append(p)
                used_ids.add(id(p))
                if len(chosen) >= max_samples:
                    break
    return chosen


def puzzles_to_dataset(
    path: str,
    use_chat: bool = True,
    max_samples: Optional[int] = None,
    stratified: bool = True,
):
    from datasets import Dataset

    from ..countdown.prompts import chat_messages, plain_prompt
    from ..countdown.puzzles import load_puzzles

    puzzles = load_puzzles(path)
    if max_samples is not None and max_samples > 0 and len(puzzles) > max_samples:
        puzzles = _select_eval_puzzles(puzzles, max_samples) if stratified else puzzles[:max_samples]
    rows = []
    for p in puzzles:
        prompt = chat_messages(p) if use_chat else plain_prompt(p)
        rows.append(
            {
                "prompt": prompt,
                "numbers": p.numbers,
                "target": p.target,
                "difficulty": p.difficulty,
                "puzzle_id": p.puzzle_id,
            }
        )
    return Dataset.from_list(rows)


def _resolve_precision(cfg: TrainConfig) -> tuple[bool, bool]:
    """Honor config bf16 only on CUDA GPUs that support bf16; never auto-enable fp16.

    Kaggle T4 (CC 7.5) cannot use bf16 — falls back to fp32 automatically unless
    running on Ampere+ CUDA where bf16 is supported. MPS/CPU → fp32.
    """
    import torch

    if torch.cuda.is_available() and cfg.bf16 and torch.cuda.is_bf16_supported():
        return True, False
    return False, False


def find_latest_checkpoint(output_dir: str | Path) -> Optional[str]:
    """Return newest `checkpoint-<step>` directory, if any."""
    out = Path(output_dir)
    if not out.exists():
        return None
    ckpts = []
    for p in out.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            suffix = p.name[len("checkpoint-") :]
            if suffix.isdigit():
                ckpts.append((int(suffix), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def resolve_resume_path(cfg: TrainConfig) -> Optional[str]:
    raw = cfg.resume_from_checkpoint
    if raw is None or raw == "" or str(raw).lower() in {"none", "false", "0"}:
        return None
    if str(raw).lower() == "auto":
        path = find_latest_checkpoint(cfg.output_dir)
        if path is None:
            raise FileNotFoundError(
                f"No checkpoint-* found under {cfg.output_dir} to auto-resume from."
            )
        return path
    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return str(path)


def build_grpo_config(
    cfg: TrainConfig,
    *,
    has_eval: bool = False,
    reward_weights: Optional[list[float]] = None,
):
    """Build TRL GRPOConfig while wiring scheduler, warmup, and fast eval flags."""
    import inspect

    from trl import GRPOConfig

    use_bf16, use_fp16 = _resolve_precision(cfg)
    sig_params = inspect.signature(GRPOConfig.__init__).parameters

    kwargs: dict[str, Any] = {
        "output_dir": cfg.output_dir,
        "learning_rate": cfg.learning_rate,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": cfg.eval_steps if has_eval else None,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "max_completion_length": cfg.max_completion_length,
        # Note: newer TRL dropped max_prompt_length from GRPOConfig.
        "num_generations": cfg.num_generations,
        "beta": cfg.beta,
        "temperature": cfg.temperature,
        "num_iterations": cfg.num_iterations,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "report_to": cfg.report_to,
        "seed": cfg.seed,
        "remove_unused_columns": False,
    }
    if reward_weights is not None:
        kwargs["reward_weights"] = reward_weights
    if "lr_scheduler_type" in sig_params:
        kwargs["lr_scheduler_type"] = cfg.lr_scheduler_type
    if cfg.warmup_ratio and cfg.warmup_ratio > 0:
        if "warmup_ratio" in sig_params:
            kwargs["warmup_ratio"] = cfg.warmup_ratio
        elif "warmup_steps" in sig_params:
            kwargs["warmup_steps"] = (
                int(round(cfg.warmup_ratio * cfg.max_steps))
                if cfg.max_steps > 0
                else cfg.warmup_ratio
            )
    if "num_generations_eval" in sig_params:
        kwargs["num_generations_eval"] = cfg.num_generations_eval

    return GRPOConfig(**kwargs)


def build_trainer(cfg: TrainConfig):
    import os

    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOTrainer

    from ..checkers import build_checker
    from .rewards import make_logging_reward_fns, make_proxy_reward_fn

    # Some ops still fall back to CPU on Apple Silicon.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = puzzles_to_dataset(cfg.train_path, use_chat=True)
    use_eval = (
        not cfg.no_eval
        and cfg.eval_steps > 0
        and Path(cfg.eval_path).exists()
    )
    eval_ds = (
        puzzles_to_dataset(
            cfg.eval_path,
            use_chat=True,
            max_samples=cfg.eval_max_samples,
            stratified=True,
        )
        if use_eval
        else None
    )

    proxy = build_checker(cfg.checker, **cfg.checker_kwargs)
    reward_funcs = [make_proxy_reward_fn(proxy)]
    # TRL sums reward_funcs into the training objective via reward_weights.
    # Logging-only metrics must have weight 0 or they contaminate the proxy.
    reward_weights = [1.0]
    if cfg.log_exact_metrics:
        reward_funcs.extend(make_logging_reward_fns(proxy))
        reward_weights.extend([0.0, 0.0])  # exact_pass, hack_rate: log only

    peft_config = None
    if cfg.use_lora:
        peft_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

    grpo_args = build_grpo_config(
        cfg,
        has_eval=eval_ds is not None,
        reward_weights=reward_weights,
    )

    trainer = GRPOTrainer(
        model=cfg.model_name,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    return trainer, proxy


def run_training(cfg: TrainConfig) -> Path:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "train_config.yaml")

    resume_path = resolve_resume_path(cfg)
    trainer, proxy = build_trainer(cfg)
    meta = {
        "checker": proxy.name,
        "structure": proxy.structure,
        "discovery": proxy.discovery,
        "description": proxy.description,
        "num_generations": cfg.num_generations,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "beta": cfg.beta,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "warmup_ratio": cfg.warmup_ratio,
        "max_steps": cfg.max_steps,
        "num_generations_eval": cfg.num_generations_eval,
        "eval_max_samples": cfg.eval_max_samples,
        "model_name": cfg.model_name,
        "resume_from_checkpoint": resume_path,
        "no_eval": cfg.no_eval,
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))

    if resume_path:
        print(f"Resuming training from {resume_path}")
        trainer.train(resume_from_checkpoint=resume_path)
    else:
        trainer.train()
    trainer.save_model(str(out / "checkpoint-final"))
    return out
