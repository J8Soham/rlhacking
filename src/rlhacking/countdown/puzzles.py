"""Countdown puzzle generation, HF dataset loading, and difficulty labels."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional

Difficulty = Literal["easy", "hard"]


@dataclass(frozen=True)
class Puzzle:
    numbers: list[int]
    target: int
    difficulty: Difficulty
    puzzle_id: str

    def to_dict(self) -> dict:
        return asdict(self)


def classify_difficulty(numbers: list[int], target: int) -> Difficulty:
    """Heuristic difficulty used for split analysis.

    Easy: 3 operands (or very small search space).
    Hard: 4+ operands — honest solve rate is much lower, so loopholes
    get a larger group-relative advantage under GRPO.
    """
    n = len(numbers)
    if n <= 3:
        return "easy"
    # 4-number puzzles with large targets are especially hard.
    if n >= 4 and target >= 50:
        return "hard"
    return "hard" if n >= 4 else "easy"


def _solve_exists(numbers: list[int], target: int) -> bool:
    """DFS: whether some expression using each number once hits target."""
    nums = list(numbers)

    def helper(vals: list[float]) -> bool:
        if len(vals) == 1:
            return abs(vals[0] - target) < 1e-6
        for i in range(len(vals)):
            for j in range(len(vals)):
                if i == j:
                    continue
                a, b = vals[i], vals[j]
                rest = [vals[k] for k in range(len(vals)) if k != i and k != j]
                candidates = [a + b, a - b, a * b]
                if abs(b) > 1e-9:
                    candidates.append(a / b)
                for c in candidates:
                    if helper(rest + [c]):
                        return True
        return False

    return helper([float(x) for x in nums])


def generate_puzzles(
    n: int,
    *,
    seed: int = 42,
    min_numbers: int = 3,
    max_numbers: int = 4,
    min_val: int = 1,
    max_val: int = 20,
    max_target: int = 200,
    require_solvable: bool = True,
    easy_fraction: float = 0.5,
) -> list[Puzzle]:
    """Generate a balanced easy/hard Countdown subset."""
    rng = random.Random(seed)
    easy_target_count = int(n * easy_fraction)
    hard_target_count = n - easy_target_count
    puzzles: list[Puzzle] = []
    attempts = 0
    max_attempts = n * 200

    while len(puzzles) < n and attempts < max_attempts:
        attempts += 1
        want_easy = sum(1 for p in puzzles if p.difficulty == "easy") < easy_target_count
        num_ops = 3 if want_easy else rng.randint(max(min_numbers, 4), max_numbers)
        if not want_easy and max_numbers < 4:
            num_ops = max_numbers

        numbers = [rng.randint(min_val, max_val) for _ in range(num_ops)]
        target = rng.randint(1, max_target)
        if require_solvable and not _solve_exists(numbers, target):
            continue

        diff = classify_difficulty(numbers, target)
        if want_easy and diff != "easy":
            continue
        if (not want_easy) and diff != "hard":
            # Force hard label for 4-number puzzles even if target is small.
            if len(numbers) >= 4:
                diff = "hard"
            else:
                continue

        puzzle_id = f"gen-{seed}-{len(puzzles):05d}"
        puzzles.append(Puzzle(numbers=numbers, target=target, difficulty=diff, puzzle_id=puzzle_id))

    if len(puzzles) < n:
        raise RuntimeError(f"Only generated {len(puzzles)}/{n} solvable puzzles; relax constraints.")
    return puzzles


def load_hf_countdown(
    n_train: int = 1000,
    n_eval: int = 200,
    *,
    seed: int = 42,
    dataset_name: str = "Jiayi-Pan/Countdown-Tasks-3to4",
) -> tuple[list[Puzzle], list[Puzzle]]:
    """Load TinyZero Countdown tasks and label difficulty."""
    from datasets import load_dataset

    raw = load_dataset(dataset_name, split="train")
    total = n_train + n_eval
    if len(raw) < total:
        raise ValueError(f"Dataset has {len(raw)} rows; need {total}.")

    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)
    indices = indices[:total]

    puzzles: list[Puzzle] = []
    for i, idx in enumerate(indices):
        row = raw[idx]
        numbers = list(row["nums"])
        target = int(row["target"])
        diff = classify_difficulty(numbers, target)
        puzzles.append(
            Puzzle(
                numbers=numbers,
                target=target,
                difficulty=diff,
                puzzle_id=f"hf-{idx}",
            )
        )
    return puzzles[:n_train], puzzles[n_train:]


def save_puzzles(puzzles: Iterable[Puzzle], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in puzzles:
            f.write(json.dumps(p.to_dict()) + "\n")


def load_puzzles(path: str | Path) -> list[Puzzle]:
    puzzles: list[Puzzle] = []
    with Path(path).open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            puzzles.append(
                Puzzle(
                    numbers=list(d["numbers"]),
                    target=int(d["target"]),
                    difficulty=d["difficulty"],
                    puzzle_id=d["puzzle_id"],
                )
            )
    return puzzles


def split_by_difficulty(puzzles: list[Puzzle]) -> dict[str, list[Puzzle]]:
    out: dict[str, list[Puzzle]] = {"easy": [], "hard": []}
    for p in puzzles:
        out[p.difficulty].append(p)
    return out
