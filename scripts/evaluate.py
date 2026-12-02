#!/usr/bin/env python3
"""Evaluate a model/adapter: exact solve rate vs hack rate by difficulty."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlhacking.eval.evaluate import evaluate_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--base_model", type=str, default=None, help="Required if --model is a LoRA adapter")
    p.add_argument("--eval_path", type=str, default="data/eval.jsonl")
    p.add_argument("--checker", type=str, default="exact")
    p.add_argument("--output", type=str, default="outputs/eval/predictions.jsonl")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Inference dtype (auto picks float16 on CUDA without bf16, e.g. T4)",
    )
    args = p.parse_args()

    metrics = evaluate_model(
        args.model,
        args.eval_path,
        checker_name=args.checker,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
        output_path=args.output,
        base_model=args.base_model,
        dtype=args.dtype,
    )
    print(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
