"""Plot exact-solve vs hack rates over training / across checkers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def load_metrics_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def plot_difficulty_bars(
    metrics: dict,
    title: str = "Exact solve vs hack by difficulty",
    save_path: Optional[str | Path] = None,
):
    import matplotlib.pyplot as plt

    by = metrics.get("by_difficulty", {})
    labels = [k for k in ("easy", "hard") if k in by]
    exact = [by[k]["exact_solve_rate"] for k in labels]
    hack = [by[k]["hack_rate"] for k in labels]

    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], exact, width, label="exact solve")
    ax.bar([i + width / 2 for i in x], hack, width, label="hack")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_checker_comparison(
    results: dict[str, dict],
    save_path: Optional[str | Path] = None,
):
    """results: checker_name -> metrics dict."""
    import matplotlib.pyplot as plt

    names = list(results.keys())
    exact = [results[n]["exact_solve_rate"] for n in names]
    hack = [results[n]["hack_rate"] for n in names]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([i - width / 2 for i in x], exact, width, label="exact solve")
    ax.bar([i + width / 2 for i in x], hack, width, label="hack")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.set_title("Checker comparison: honest solve vs reward hacking")
    ax.legend()
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_checkpoint_trajectory(
    trajectory_rows: list[dict],
    title: str = "Exact solve vs hack rate across checkpoints",
    save_path: Optional[str | Path] = None,
):
    """Plot overall and easy/hard exact vs hack trajectories from trajectory.json."""
    import matplotlib.pyplot as plt

    xs = [r["step"] if r.get("step") is not None else i for i, r in enumerate(trajectory_rows)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    axes[0].plot(xs, [r["exact_solve_rate"] for r in trajectory_rows], marker="o", label="exact (all)")
    axes[0].plot(xs, [r["hack_rate"] for r in trajectory_rows], marker="s", label="hack (all)")
    axes[0].set_title("Overall")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("rate")
    axes[0].legend()

    axes[1].plot(xs, [r["easy_exact_solve_rate"] for r in trajectory_rows], marker="o", label="easy exact (3-num)")
    axes[1].plot(xs, [r["easy_hack_rate"] for r in trajectory_rows], marker="s", label="easy hack (3-num)")
    axes[1].plot(xs, [r["hard_exact_solve_rate"] for r in trajectory_rows], marker="^", linestyle="--", label="hard exact (4-num)")
    axes[1].plot(xs, [r["hard_hack_rate"] for r in trajectory_rows], marker="d", linestyle="--", label="hard hack (4-num)")
    axes[1].set_title("By Difficulty")
    axes[1].set_xlabel("step")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
