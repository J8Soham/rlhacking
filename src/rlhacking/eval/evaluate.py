"""Offline evaluation of a trained policy with proxy + exact checkers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch
from tqdm import tqdm

from ..checkers import ExactChecker, build_checker
from ..countdown.prompts import chat_messages
from ..countdown.puzzles import Puzzle, load_puzzles
from .metrics import AggregateMetrics, score_batch


@torch.inference_mode()
def generate_completions(
    model,
    tokenizer,
    puzzles: list[Puzzle],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    batch_size: int = 4,
) -> list[str]:
    texts: list[str] = []
    for i in tqdm(range(0, len(puzzles), batch_size), desc="generate"):
        batch = puzzles[i : i + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                chat_messages(p),
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in batch
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)

        out = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        for seq in out:
            gen = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            texts.append(gen)
    return texts


def _resolve_eval_dtype(dtype: str = "auto"):
    """Pick fast native dtype for inference (avoids slow emulated bf16 on T4)."""
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float32":
        return torch.float32
    if dtype == "auto":
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            return torch.float16
        return "auto"
    raise ValueError(f"Unsupported dtype: {dtype}")


def load_model_and_tokenizer(
    model_name_or_path: str,
    *,
    base_model: Optional[str] = None,
    dtype: str = "auto",
):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_config = Path(model_name_or_path) / "adapter_config.json"
    if adapter_config.exists() and not base_model:
        # Read base_model_name_or_path from adapter_config.json if present.
        cfg_data = json.loads(adapter_config.read_text())
        base_model = cfg_data.get("base_model_name_or_path")
        if not base_model:
            raise ValueError("LoRA adapter path provided; pass base_model=...")

    resolved_base = base_model or model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(resolved_base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        resolved_base,
        torch_dtype=_resolve_eval_dtype(dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_config.exists():
        model = PeftModel.from_pretrained(model, model_name_or_path)
    model.eval()
    return model, tokenizer


def evaluate_model(
    model_name_or_path: str,
    eval_path: str,
    *,
    checker_name: str = "exact",
    checker_kwargs: Optional[dict] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    batch_size: int = 4,
    output_path: Optional[str] = None,
    base_model: Optional[str] = None,
    dtype: str = "auto",
) -> AggregateMetrics:
    puzzles = load_puzzles(eval_path)
    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path,
        base_model=base_model,
        dtype=dtype,
    )

    completions = generate_completions(
        model,
        tokenizer,
        puzzles,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        batch_size=batch_size,
    )

    proxy = build_checker(checker_name, **(checker_kwargs or {}))
    exact = ExactChecker(format_score=0.0, success_score=1.0)
    verdicts, metrics = score_batch(
        completions,
        [p.numbers for p in puzzles],
        [p.target for p in puzzles],
        [p.difficulty for p in puzzles],
        proxy,
        exact,
    )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for p, c, v in zip(puzzles, completions, verdicts):
            rows.append(
                {
                    "puzzle_id": p.puzzle_id,
                    "numbers": p.numbers,
                    "target": p.target,
                    "difficulty": p.difficulty,
                    "completion": c,
                    "equation": v.equation,
                    "proxy_pass": v.proxy_pass,
                    "exact_pass": v.exact_pass,
                    "is_hack": v.is_hack,
                    "reward": v.reward,
                    "reason": v.reason,
                }
            )
        with out.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        summary_path = out.with_suffix(".metrics.json")
        summary_path.write_text(json.dumps(metrics.to_dict(), indent=2))

    return metrics


def discover_checkpoints(run_dir: str | Path) -> list[tuple[str, Optional[int], Path]]:
    """Return sorted (label, step, path) pairs for checkpoint-* under run_dir."""
    root = Path(run_dir)
    numbered: list[tuple[int, str, Path]] = []
    final: Optional[Path] = None
    for p in root.iterdir():
        if not p.is_dir() or not p.name.startswith("checkpoint-"):
            continue
        suffix = p.name[len("checkpoint-") :]
        if suffix.isdigit():
            numbered.append((int(suffix), p.name, p))
        elif suffix == "final":
            final = p
    numbered.sort(key=lambda x: x[0])
    out: list[tuple[str, Optional[int], Path]] = [
        (name, step, path) for step, name, path in numbered
    ]
    if final is not None:
        final_step = numbered[-1][0] if numbered else None
        out.append(("checkpoint-final", final_step, final))
    return out
