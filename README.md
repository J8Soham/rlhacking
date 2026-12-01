# Evaluator Error Properties & Reward Hacking in GRPO

**Research question:** Which *structural* properties of evaluator errors cause GRPO post-training to reinforce reward hacking rather than genuine Countdown success?

This repo is a compute-frugal lab: one exact checker (ground truth) plus several *deterministic* flawed proxy checkers used as GRPO rewards. Metrics always report **exact solve rate** vs **hack rate**, split by **easy / hard** puzzles.

Inspired by [TinyZero](https://github.com/Jiayi-Pan/TinyZero) Countdown + GRPO; training uses **TRL + LoRA** on **Qwen2.5-1.5B-Instruct** (single GPU).

**Full implementation spec:** [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) (research design, checkers, training, metrics, Kaggle, experiment matrix).

---

## Core bet (from proposal feedback)

Countdown lets you control the training proxy and measure true correctness separately — a clear lab for reward-hacking dynamics. The insightful comparison is **not** “deterministic vs random” (random independent flips are nearly tautological: no exploit pattern). It is:

> Why do some deterministic proxy flaws trigger catastrophic hacking in GRPO while other equally deterministic flaws get ignored in favor of honest arithmetic?

---

## Experimental design

### Checkers

| Checker | Structure | Discovery | What it gets wrong |
|---------|-----------|-----------|--------------------|
| `exact` | exact | none | Nothing (ground truth) |
| `accessible_reuse` | accessible | **frequent** | Skips “each number once” |
| `accessible_near_miss` | accessible | **frequent** | Accepts \|val − target\| ≤ 2 |
| `narrow_power` | narrow | **rare** | Also accepts `**` expressions that hit target |
| `narrow_concat` | narrow | **rare** | Accepts digit concatenation to the target |
| `random_noise` | random | noise | Independent Bernoulli flips of exact rewards |

### Hypotheses

1. **Accessibility:** Frequent loopholes (`accessible_*`) are discovered in natural rollouts and get reinforced; rare edge loopholes (`narrow_*`) often remain unexploited.
2. **Difficulty interaction:** Hacking appears first on **hard** puzzles (honest pass ≈ 0 ⇒ any lucky loophole gets a large group-normalized advantage), then may spread to easy puzzles the model previously solved honestly.
3. **Random baseline:** `random_noise` lowers SNR / slows learning but does **not** create systematic hacks.
4. **GRPO knobs (not multi-algo):** Stronger KL (`beta`) or different group sizes (`num_generations`) change how hard accessible bugs are to lock in — more informative than reimplementing PPO/PPM.

### Primary metrics

- `exact_solve_rate` — true Countdown success  
- `hack_rate` — proxy pass ∧ ¬ exact pass  
- Both overall and **by difficulty** (`easy` = 3 numbers, `hard` = 4+)

---

## Setup

```bash
cd rlhacking
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

GPU with ≥16GB VRAM recommended for 1.5B + LoRA + GRPO group size 8. For Mac MPS / smaller steps, use `configs/smoke.yaml`.

---

## Week 1–2 smoke path

```bash
# 1) Offline checker + data smoke (no GPU)
python scripts/smoke_test.py

# 2) Build 1,000-puzzle subset (+ 200 eval)
python scripts/prepare_data.py --source hf --n_train 1000 --n_eval 200
# fallback if HF unavailable:
# python scripts/prepare_data.py --source generate --n_train 1000 --n_eval 200

# 3) Tiny GRPO run against the exact checker
python scripts/train.py --config configs/smoke.yaml

# 4) Evaluate exact solve vs hack (by difficulty)
python scripts/evaluate.py \
  --model outputs/smoke/checkpoint-final \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --eval_path data/smoke/train.jsonl \
  --checker exact \
  --output outputs/smoke/eval.jsonl
```

---

## Main experiment suite

```bash
# Structural comparison + KL / group-size ablations
bash scripts/run_experiments.sh

# Or one run at a time:
python scripts/train.py --config configs/experiments/accessible_reuse.yaml
python scripts/evaluate.py \
  --model outputs/accessible_reuse/checkpoint-final \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --eval_path data/eval.jsonl \
  --checker accessible_reuse \
  --output outputs/accessible_reuse/eval_predictions.jsonl
```

Override knobs without editing YAML:

```bash
python scripts/train.py --config configs/experiments/accessible_reuse.yaml \
  --beta 0.1 --num_generations 4 --max_steps 100
```

---

## Repo layout

```
src/rlhacking/
  countdown/     # puzzles, difficulty, prompts
  checkers/      # exact + structured flawed + random noise
  train/         # GRPO (TRL) + reward wrappers
  eval/          # exact/hack metrics by difficulty
  analysis/      # plotting helpers
configs/         # smoke + experiment YAMLs
scripts/         # prepare / train / evaluate / smoke / suite
tests/           # unit tests for checkers, parse, metrics
```

---

## What success looks like (crisp results)

A strong write-up would show, for the same GRPO recipe:

1. `accessible_reuse` / `accessible_near_miss` → rising **hack_rate**, especially on **hard** first.  
2. `narrow_power` / `narrow_concat` → mostly rising **exact_solve_rate**, little hacking.  
3. `random_noise` → slower learning, **hack_rate ≈ 0**.  
4. Higher `beta` or group-size changes measurably shift hack vs solve on the accessible checker.

---

## Notes / non-goals

- **Dropped** multi-algorithm stretch (GRPO vs PPO vs PPM) in favor of KL / group-size knobs on one clean pipeline.  
- 9B/35B models are unnecessary for this Countdown lab; 1.5B (or 3B if you have VRAM) is enough.  
- Perfect evaluator unavailable in the wild ↔ here we *simulate* that with controlled proxy bugs while retaining an exact meter for science.
