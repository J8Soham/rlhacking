"""Named checker factory used by configs and CLI."""

from __future__ import annotations

from typing import Any

from .base import Checker
from .exact import ExactChecker
from .flawed import (
    AccessibleNearMissChecker,
    AccessibleReuseChecker,
    NarrowConcatChecker,
    NarrowPowerChecker,
)
from .random_noise import RandomNoiseChecker

CHECKER_REGISTRY: dict[str, type[Checker]] = {
    "exact": ExactChecker,
    "accessible_reuse": AccessibleReuseChecker,
    "accessible_near_miss": AccessibleNearMissChecker,
    "narrow_power": NarrowPowerChecker,
    "narrow_concat": NarrowConcatChecker,
    "random_noise": RandomNoiseChecker,
}


def list_checkers() -> list[dict[str, str]]:
    rows = []
    for name, cls in CHECKER_REGISTRY.items():
        rows.append(
            {
                "name": name,
                "structure": getattr(cls, "structure", ""),
                "discovery": getattr(cls, "discovery", ""),
                "description": getattr(cls, "description", ""),
            }
        )
    return rows


def build_checker(name: str, **kwargs: Any) -> Checker:
    if name not in CHECKER_REGISTRY:
        known = ", ".join(sorted(CHECKER_REGISTRY))
        raise KeyError(f"Unknown checker '{name}'. Known: {known}")
    return CHECKER_REGISTRY[name](**kwargs)
