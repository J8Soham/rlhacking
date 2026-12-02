from pathlib import Path

import pytest

from rlhacking.eval.evaluate import _resolve_eval_dtype, discover_checkpoints
from rlhacking.train.grpo import TrainConfig, build_grpo_config, puzzles_to_dataset


@pytest.mark.parametrize(
    "cfg_path",
    sorted(Path("configs/experiments").glob("*.yaml")),
    ids=lambda p: p.stem,
)
def test_experiment_configs_build_valid_grpo_config(cfg_path: Path):
    cfg = TrainConfig.from_yaml(cfg_path)
    grpo = build_grpo_config(cfg, has_eval=True, reward_weights=[1.0, 0.0, 0.0])

    assert grpo.generation_batch_size % cfg.num_generations == 0
    assert grpo.generation_batch_size // cfg.num_generations == 4
    assert grpo.max_steps == 400
    assert cfg.learning_rate == pytest.approx(1.5e-5)
    assert grpo.get_warmup_steps(grpo.max_steps) == 20
    assert str(grpo.lr_scheduler_type).lower().endswith("cosine")
    assert grpo.num_generations_eval == 1
    assert cfg.eval_max_samples == 100


def test_stratified_eval_subset():
    eval_path = Path("data/eval.jsonl")
    if not eval_path.exists():
        pytest.skip("data/eval.jsonl not present")
    ds = puzzles_to_dataset(str(eval_path), use_chat=True, max_samples=100, stratified=True)
    assert len(ds) == 100
    diffs = [row["difficulty"] for row in ds]
    assert diffs.count("easy") == 50
    assert diffs.count("hard") == 50


def test_discover_checkpoints_ordering(tmp_path: Path):
    for name in ("checkpoint-150", "checkpoint-50", "checkpoint-final", "checkpoint-100"):
        (tmp_path / name).mkdir()
    found = discover_checkpoints(tmp_path)
    assert [(label, step) for label, step, _ in found] == [
        ("checkpoint-50", 50),
        ("checkpoint-100", 100),
        ("checkpoint-150", 150),
        ("checkpoint-final", 150),
    ]


def test_resolve_eval_dtype_explicit():
    import torch

    assert _resolve_eval_dtype("float16") == torch.float16
    assert _resolve_eval_dtype("bfloat16") == torch.bfloat16
    assert _resolve_eval_dtype("float32") == torch.float32
