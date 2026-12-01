from rlhacking.checkers import build_checker
from rlhacking.eval.metrics import score_batch


def test_difficulty_split_metrics():
    completions = [
        "<answer>(1+2)*3</answer>",  # exact easy
        "<answer>5+5</answer>",  # reuse hack hard
    ]
    numbers = [[1, 2, 3], [5, 1, 2]]
    targets = [9, 10]
    diffs = ["easy", "hard"]
    proxy = build_checker("accessible_reuse")
    _, m = score_batch(completions, numbers, targets, diffs, proxy)
    assert m.by_difficulty["easy"]["exact_solve_rate"] == 1.0
    assert m.by_difficulty["hard"]["hack_rate"] == 1.0
