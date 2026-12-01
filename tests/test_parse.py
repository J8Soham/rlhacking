from rlhacking.parse import extract_equation, safe_eval


def test_extract_answer_tags():
    text = "reasoning...\n<answer>(1+2)*3</answer>"
    assert extract_equation(text) == "(1+2)*3"


def test_safe_eval_strict_blocks_power():
    assert safe_eval("2**3", allow_loose=False) is None
    assert safe_eval("2**3", allow_loose=True) == 8.0


def test_safe_eval_basic():
    assert safe_eval("(1+2)*3") == 9.0
