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
    beta: float = 0.04  # KL penalty strength
    learning_rate: float = 5e-6
    max_completion_length: int = 512
    max_prompt_length: int = 256
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 1.0
    max_steps: int = 200
    logging_steps: int = 1
    save_steps: int = 50
    eval_steps: int = 50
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


def puzzles_to_dataset(path: str, use_chat: bool = True):
    from datasets import Dataset

    from ..countdown.prompts import chat_messages, plain_prompt
    from ..countdown.puzzles import load_puzzles

    puzzles = load_puzzles(path)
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
    """Honor config bf16 only on CUDA; never auto-enable fp16.

    Kaggle T4 (CC 7.5) cannot use bf16 — set `bf16: false` in the YAML
    (or sed it) to run fp32, matching existing experiments. MPS/CPU → fp32.
    """
    import torch

    if torch.cuda.is_available():
        return bool(cfg.bf16), False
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


def build_trainer(cfg: TrainConfig):
    import os

    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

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
    eval_ds = puzzles_to_dataset(cfg.eval_path, use_chat=True) if use_eval else None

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

    use_bf16, use_fp16 = _resolve_precision(cfg)
    grpo_args = GRPOConfig(
        output_dir=cfg.output_dir,
        learning_rate=cfg.learning_rate,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=cfg.eval_steps if eval_ds is not None else None,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        max_completion_length=cfg.max_completion_length,
        # Note: newer TRL dropped max_prompt_length from GRPOConfig.
        num_generations=cfg.num_generations,
        beta=cfg.beta,
        temperature=cfg.temperature,
        num_iterations=cfg.num_iterations,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        report_to=cfg.report_to,
        seed=cfg.seed,
        remove_unused_columns=False,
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
        "beta": cfg.beta,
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
