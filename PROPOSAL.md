# Project Proposal (Incorporating Feedback)

**Soham Jain — Evaluator Error Properties & Reward Hacking in RL Post-Training**

## Motivation

Reward hacking is a core alignment problem: when RL post-training optimizes a proxy reward instead of true task success, models exploit the proxy’s flaws. This project asks which **properties of evaluator errors** cause GRPO to reinforce hacking rather than genuine success.

## Refined research question (feedback)

Not “deterministic vs random” in isolation — independent zero-mean reward noise is nearly tautological (no repeatable exploit pattern; it only lowers SNR). The insightful question is:

> Among **deterministic / rule-based** evaluator bugs, which **structural** properties make some flaws catastrophically hackable under GRPO while others are ignored in favor of honest solving?

## Environment

**Countdown** arithmetic puzzles (numbers + target → valid expression).  
Training reward = chosen **proxy checker**. Science meter = **exact checker**.

## Experimental axes

1. **Discovery / exploration accessibility**
   - Frequent loopholes (missed number-uniqueness; near-miss tolerance)
   - Rare syntactic/edge loopholes (`**`, concatenation)
2. **Puzzle difficulty interaction**
   - Track exact solve vs hack on easy (3-number) vs hard (4-number) puzzles
   - Hypothesis: hacking starts on hard (honest pass ≈ 0), then spreads to easy
3. **Random noise** as sanity baseline only
4. **GRPO knobs** (KL `beta`, group size) instead of PPO/PPM stretch goals

## Compute-frugal plan

- Model: Qwen2.5-1.5B-Instruct + LoRA (TRL GRPO)
- Data: 1,000-puzzle Countdown subset (+ held-out eval)
- Week 1–2: exact + 2 flawed checkers smoke-running end-to-end

## Success criteria

Show differential hacking across structured deterministic bugs; show difficulty-order dynamics; show noise ≠ structured exploit; optionally show KL/group-size modulation of hacking on one accessible bug.
