#!/usr/bin/env python3
"""Prepare Countdown train/eval JSONL (HF or local generator)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlhacking.countdown.puzzles import (  # noqa: E402
    generate_puzzles,
    load_hf_countdown,
    save_puzzles,
    split_by_difficulty,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=str, default="data")
    p.add_argument("--n_train", type=int, default=1000)
    p.add_argument("--n_eval", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--source",
        choices=["hf", "generate"],
        default="hf",
        help="hf = Jiayi-Pan/Countdown-Tasks-3to4; generate = local solvable puzzles",
    )
    p.add_argument("--easy_fraction", type=float, default=0.5)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.source == "hf":
        try:
            train, ev = load_hf_countdown(args.n_train, args.n_eval, seed=args.seed)
        except Exception as e:
            print(f"HF load failed ({e}); falling back to local generator.")
            train = generate_puzzles(
                args.n_train, seed=args.seed, easy_fraction=args.easy_fraction
            )
            ev = generate_puzzles(
                args.n_eval, seed=args.seed + 1, easy_fraction=args.easy_fraction
            )
    else:
        train = generate_puzzles(
            args.n_train, seed=args.seed, easy_fraction=args.easy_fraction
        )
        ev = generate_puzzles(
            args.n_eval, seed=args.seed + 1, easy_fraction=args.easy_fraction
        )

    save_puzzles(train, out / "train.jsonl")
    save_puzzles(ev, out / "eval.jsonl")

    for split_name, puzzles in ("train", train), ("eval", ev):
        parts = split_by_difficulty(puzzles)
        print(
            f"{split_name}: n={len(puzzles)} "
            f"easy={len(parts['easy'])} hard={len(parts['hard'])}"
        )
    print(f"Wrote {out / 'train.jsonl'} and {out / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
