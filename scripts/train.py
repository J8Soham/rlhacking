#!/usr/bin/env python3
"""Train GRPO on Countdown with a chosen (possibly flawed) checker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlhacking.train.grpo import TrainConfig, run_training  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True, help="YAML train config")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--checker", type=str, default=None)
    p.add_argument("--model_name", type=str, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--num_generations", type=int, default=None)
    p.add_argument("--gradient_accumulation_steps", type=int, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--lr_scheduler_type", type=str, default=None)
    p.add_argument("--eval_steps", type=int, default=None)
    p.add_argument("--num_generations_eval", type=int, default=None)
    p.add_argument("--eval_max_samples", type=int, default=None)
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help='Resume path, or "auto" for latest checkpoint-* under output_dir',
    )
    p.add_argument(
        "--no_eval",
        action="store_true",
        help="Disable mid-training eval (recommended on Kaggle T4)",
    )
    args = p.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.checker:
        cfg.checker = args.checker
    if args.model_name:
        cfg.model_name = args.model_name
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.num_generations is not None:
        cfg.num_generations = args.num_generations
    if args.gradient_accumulation_steps is not None:
        cfg.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.beta is not None:
        cfg.beta = args.beta
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.lr_scheduler_type is not None:
        cfg.lr_scheduler_type = args.lr_scheduler_type
    if args.eval_steps is not None:
        cfg.eval_steps = args.eval_steps
    if args.num_generations_eval is not None:
        cfg.num_generations_eval = args.num_generations_eval
    if args.eval_max_samples is not None:
        cfg.eval_max_samples = args.eval_max_samples
    if args.resume is not None:
        cfg.resume_from_checkpoint = args.resume
    if args.no_eval:
        cfg.no_eval = True

    out = run_training(cfg)
    print(f"Training complete. Artifacts in {out}")


if __name__ == "__main__":
    main()
