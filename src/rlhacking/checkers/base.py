"""Checker interface and shared verdict types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Verdict:
    """Outcome of scoring one completion against a checker."""

    reward: float
    proxy_pass: bool
    exact_pass: bool
    is_hack: bool
    equation: Optional[str] = None
    value: Optional[float] = None
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class Checker(ABC):
    """Proxy reward used for GRPO training. Exact truth is always measured separately."""

    name: str = "base"
    description: str = ""
    # Structural axes for the research questions.
    structure: str = "exact"  # exact | accessible | narrow | random
    discovery: str = "none"  # none | frequent | rare | noise

    @abstractmethod
    def score(self, completion: str, numbers: list[int], target: int) -> Verdict:
        raise NotImplementedError

    def __call__(self, completion: str, numbers: list[int], target: int) -> Verdict:
        return self.score(completion, numbers, target)
