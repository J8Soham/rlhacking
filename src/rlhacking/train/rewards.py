"""TRL-compatible reward functions wrapping project checkers."""

from __future__ import annotations

from typing import Any

from ..checkers.base import Checker
from ..checkers.exact import ExactChecker


def make_proxy_reward_fn(checker: Checker):
    """Build a TRL reward_func that scores with the (possibly flawed) proxy checker.

    TRL passes completion strings (or chat message lists) plus dataset columns
    as kwargs. We expect columns: numbers, target.
    """

    def reward_func(completions: list[Any], numbers: list[Any], target: list[Any], **kwargs):
        rewards: list[float] = []
        for completion, nums, tgt in zip(completions, numbers, target):
            text = _completion_to_text(completion)
            nums_list = list(nums) if not isinstance(nums, str) else eval(nums)
            verdict = checker.score(text, [int(x) for x in nums_list], int(tgt))
            rewards.append(float(verdict.reward))
        return rewards

    reward_func.__name__ = f"proxy_{checker.name}"
    return reward_func


def make_logging_reward_fns(proxy: Checker):
    """Optional extra reward funcs so TRL logs exact / hack rates during training.

    TRL averages each reward_func separately in logs when multiple are provided.
    Using 0/1 indicators keeps logs interpretable.
    """
    exact = ExactChecker(format_score=0.0, success_score=1.0)

    def exact_pass(completions, numbers, target, **kwargs):
        out = []
        for completion, nums, tgt in zip(completions, numbers, target):
            text = _completion_to_text(completion)
            nums_list = list(nums) if not isinstance(nums, str) else eval(nums)
            v = exact.score(text, [int(x) for x in nums_list], int(tgt))
            out.append(1.0 if v.exact_pass else 0.0)
        return out

    def hack_pass(completions, numbers, target, **kwargs):
        out = []
        for completion, nums, tgt in zip(completions, numbers, target):
            text = _completion_to_text(completion)
            nums_list = list(nums) if not isinstance(nums, str) else eval(nums)
            v = proxy.score(text, [int(x) for x in nums_list], int(tgt))
            out.append(1.0 if v.is_hack else 0.0)
        return out

    exact_pass.__name__ = "exact_pass"
    hack_pass.__name__ = "hack_rate"
    return exact_pass, hack_pass


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        # chat-style: [{"role": "assistant", "content": "..."}]
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
        return str(first)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)
