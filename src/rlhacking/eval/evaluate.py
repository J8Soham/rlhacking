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
) -> AggregateMetrics:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    puzzles = load_puzzles(eval_path)
    tokenizer = AutoTokenizer.from_pretrained(
        base_model or model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model or model_name_or_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    # If path looks like a LoRA adapter dir, wrap it.
    adapter_config = Path(model_name_or_path) / "adapter_config.json"
    if adapter_config.exists() and base_model:
        model = PeftModel.from_pretrained(model, model_name_or_path)
    elif adapter_config.exists() and not base_model:
        # Try loading adapter on itself if user passed adapter path only with base in config.
        raise ValueError("LoRA adapter path provided; pass base_model=...")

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
