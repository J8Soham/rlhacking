from pathlib import Path

from rlhacking.train.grpo import TrainConfig, find_latest_checkpoint, resolve_resume_path


def test_find_latest_checkpoint(tmp_path: Path):
    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-final").mkdir()
    assert find_latest_checkpoint(tmp_path).endswith("checkpoint-100")


def test_resolve_resume_auto(tmp_path: Path):
    (tmp_path / "checkpoint-50").mkdir()
    cfg = TrainConfig(output_dir=str(tmp_path), resume_from_checkpoint="auto")
    assert resolve_resume_path(cfg).endswith("checkpoint-50")


def test_resolve_resume_none():
    cfg = TrainConfig(resume_from_checkpoint=None)
    assert resolve_resume_path(cfg) is None
