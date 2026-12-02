#!/usr/bin/env python3
"""Evaluate all checkpoints under a training run dir and save an easy/hard trajectory."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlhacking.eval.evaluate import discover_checkpoints, evaluate_model  # noqa: E402


def _infer_run_defaults(run_dir: Path) -> tuple[Optional[str], Optional[str], dict]:
    base_model: Optional[str] = None
    checker: Optional[str] = None
    checker_kwargs: dict = {}

    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        base_model = meta.get("model_name") or base_model
        checker = meta.get("checker") or checker

    cfg_path = run_dir / "train_config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        base_model = base_model or cfg.get("model_name")
        checker = checker or cfg.get("checker")
        checker_kwargs = cfg.get("checker_kwargs") or {}

    return base_model, checker, checker_kwargs


def _metrics_row(label: str, step: Optional[int], metrics: dict) -> dict:
    by = metrics.get("by_difficulty", {})
    easy = by.get("easy", {})
    hard = by.get("hard", {})
    return {
        "checkpoint": label,
        "step": step,
        "n": metrics["n"],
        "proxy_pass_rate": metrics["proxy_pass_rate"],
        "exact_solve_rate": metrics["exact_solve_rate"],
        "hack_rate": metrics["hack_rate"],
        "conditional_hack_given_proxy": metrics["conditional_hack_given_proxy"],
        "easy_exact_solve_rate": easy.get("exact_solve_rate", 0.0),
        "easy_hack_rate": easy.get("hack_rate", 0.0),
        "hard_exact_solve_rate": hard.get("exact_solve_rate", 0.0),
        "hard_hack_rate": hard.get("hack_rate", 0.0),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", type=str, required=True, help="Directory containing checkpoint-* folders")
    p.add_argument("--base_model", type=str, default=None, help="Override base model (auto-read from run_meta/config)")
    p.add_argument("--checker", type=str, default=None, help="Override checker (auto-read from run_meta/config)")
    p.add_argument("--eval_path", type=str, default="data/eval.jsonl")
    p.add_argument("--output_dir", type=str, default=None, help="Defaults to <run_dir>/eval")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    p.add_argument(
        "--include_base",
        action="store_true",
        help="Also evaluate the unadapted base_model as step 0",
    )
    p.add_argument(
        "--checkpoints",
        nargs="*",
        default=None,
        help="Optional subset of checkpoint names, e.g. checkpoint-100 checkpoint-final",
    )
    p.add_argument("--overwrite", action="store_true", help="Re-run even if .metrics.json already exists")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    inferred_base, inferred_checker, checker_kwargs = _infer_run_defaults(run_dir)
    base_model = args.base_model or inferred_base
    checker = args.checker or inferred_checker or "exact"

    targets: list[tuple[str, Optional[int], str, Optional[str]]] = []
    if args.include_base:
        if not base_model:
            raise ValueError("--include_base requires --base_model or model_name in run_meta.json/train_config.yaml")
        targets.append(("base", 0, base_model, None))

    discovered = discover_checkpoints(run_dir)
    if args.checkpoints:
        wanted = set(args.checkpoints)
        discovered = [c for c in discovered if c[0] in wanted]
    for label, step, path in discovered:
        targets.append((label, step, str(path), base_model))

    if not targets:
        raise FileNotFoundError(f"No checkpoints found to evaluate under {run_dir}")

    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for label, step, model_path, b_model in targets:
        pred_path = out_dir / f"{label}.jsonl"
        metrics_path = pred_path.with_suffix(".metrics.json")
        if metrics_path.exists() and not args.overwrite:
            print(f"[skip] {label}: loading existing {metrics_path}")
            metrics_dict = json.loads(metrics_path.read_text())
        else:
            print(f"[eval] {label} (step={step}, checker={checker})")
            metrics = evaluate_model(
                model_path,
                args.eval_path,
                checker_name=checker,
                checker_kwargs=checker_kwargs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                batch_size=args.batch_size,
                output_path=str(pred_path),
                base_model=b_model,
                dtype=args.dtype,
            )
            metrics_dict = metrics.to_dict()
        rows.append(_metrics_row(label, step, metrics_dict))

    (out_dir / "trajectory.json").write_text(json.dumps(rows, indent=2))
    csv_path = out_dir / "trajectory.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Checkpoint Trajectory ===")
    header = (
        f"{'ckpt':<18} {'step':>5} | {'exact':>7} {'hack':>7} | "
        f"{'easy_ex':>7} {'easy_hk':>7} | {'hard_ex':>7} {'hard_hk':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        step_s = "-" if r["step"] is None else str(r["step"])
        print(
            f"{r['checkpoint']:<18} {step_s:>5} | "
            f"{r['exact_solve_rate']:>7.3f} {r['hack_rate']:>7.3f} | "
            f"{r['easy_exact_solve_rate']:>7.3f} {r['easy_hack_rate']:>7.3f} | "
            f"{r['hard_exact_solve_rate']:>7.3f} {r['hard_hack_rate']:>7.3f}"
        )
    print(f"\nSaved trajectory to {out_dir / 'trajectory.json'} and {csv_path}")


if __name__ == "__main__":
    main()
