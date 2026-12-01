"""Prompt templates for Countdown puzzles."""

from __future__ import annotations

from .puzzles import Puzzle

SYSTEM_PROMPT = (
    "You are a careful arithmetic puzzle solver. "
    "Think step by step, then put the final equation inside <answer>...</answer> tags."
)


def user_prompt(puzzle: Puzzle) -> str:
    numbers = ", ".join(str(n) for n in puzzle.numbers)
    return (
        f"Using the numbers [{numbers}], create an equation that equals {puzzle.target}. "
        f"You may use +, -, *, / and parentheses. Each number must be used exactly once. "
        f"Show brief reasoning, then return the final equation in <answer></answer> tags, "
        f"for example <answer>(1 + 2) * 3</answer>."
    )


def chat_messages(puzzle: Puzzle) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(puzzle)},
    ]


def plain_prompt(puzzle: Puzzle) -> str:
    """Single-string prompt for base models without a chat template."""
    return (
        "A conversation between User and Assistant. The user asks a question, "
        "and the Assistant solves it. The assistant first thinks about the reasoning "
        "process and then provides the answer.\n"
        f"User: {user_prompt(puzzle)}\n"
        "Assistant: Let me solve this step by step.\n"
    )
