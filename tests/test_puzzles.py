from rlhacking.countdown.puzzles import classify_difficulty, generate_puzzles, split_by_difficulty


def test_classify_difficulty():
    assert classify_difficulty([1, 2, 3], 6) == "easy"
    assert classify_difficulty([1, 2, 3, 4], 100) == "hard"


def test_generate_balanced():
    puzzles = generate_puzzles(20, seed=1, easy_fraction=0.5, require_solvable=True)
    parts = split_by_difficulty(puzzles)
    assert len(puzzles) == 20
    assert len(parts["easy"]) >= 8
    assert len(parts["hard"]) >= 8
