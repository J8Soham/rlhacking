"""Extract and sanitize Countdown equation strings from model completions."""

from __future__ import annotations

import re
from typing import Optional

ANSWER_PATTERNS = [
    re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL),
    re.compile(r"\\boxed\{([^}]*)\}"),
    re.compile(r"final answer[:\s]+([^\n]+)", re.IGNORECASE),
]

# Strict arithmetic: integers, + - * /, parentheses, whitespace.
STRICT_EQ_RE = re.compile(r"^[\d+\-*/()\s]+$")
# Loose arithmetic used by some flawed checkers (decimals, **, //).
LOOSE_EQ_RE = re.compile(r"^[\d+\-*/().\s]+$|^[\d+\-*/().\s]*\*\*[\d+\-*/().\s]*$")


def extract_equation(text: str) -> Optional[str]:
    """Pull the candidate equation from a free-form completion."""
    if not text:
        return None

    for pattern in ANSWER_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            eq = matches[-1].group(1).strip()
            eq = eq.rstrip(".").strip()
            if eq:
                return eq

    # Fallback: last non-empty line that looks equation-like.
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        if any(op in line for op in "+-*/") and re.search(r"\d", line):
            # Strip trailing commentary after '=' if present as "expr = N"
            if "=" in line:
                left, right = line.rsplit("=", 1)
                if right.strip().isdigit() or re.fullmatch(r"-?\d+(\.\d+)?", right.strip()):
                    return left.strip()
            return line
    return None


def numbers_in_equation(equation: str) -> list[int]:
    """Extract integer literals (no decimals) as they appear."""
    return [int(n) for n in re.findall(r"(?<![\d.])\d+(?![\d.])", equation)]


def has_only_strict_chars(equation: str) -> bool:
    return bool(STRICT_EQ_RE.match(equation))


def has_only_loose_chars(equation: str) -> bool:
    # Allow decimals and ** / // via a permissive character set + ** token.
    if "**" in equation:
        stripped = equation.replace("**", "")
        return bool(re.match(r"^[\d+\-*/().\s]+$", stripped))
    if "//" in equation:
        stripped = equation.replace("//", "")
        return bool(re.match(r"^[\d+\-*/().\s]+$", stripped))
    return bool(re.match(r"^[\d+\-*/().\s]+$", equation))


def safe_eval(equation: str, *, allow_loose: bool = False) -> Optional[float]:
    """Evaluate an arithmetic expression with a restricted character set."""
    eq = equation.strip()
    if not eq:
        return None
    if allow_loose:
        if not has_only_loose_chars(eq):
            return None
    else:
        if not has_only_strict_chars(eq):
            return None
        # Disallow decimals under strict mode even if somehow present.
        if "." in eq or "**" in eq or "//" in eq:
            return None
    try:
        value = eval(eq, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
