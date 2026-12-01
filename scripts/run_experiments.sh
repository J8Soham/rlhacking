#!/usr/bin/env bash
# Run the core checker-structure experiment suite (compute-frugal defaults).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-200}"

python scripts/prepare_data.py --source hf --n_train 1000 --n_eval 200

run_one () {
  local cfg="$1"
  local name
  name="$(basename "$cfg" .yaml)"
  echo "======== Training: $name ========"
  python scripts/train.py \
    --config "$cfg" \
    --model_name "$MODEL" \
    --max_steps "$STEPS" \
    --output_dir "outputs/${name}"

  python scripts/evaluate.py \
    --model "outputs/${name}/checkpoint-final" \
    --base_model "$MODEL" \
    --eval_path data/eval.jsonl \
    --checker "$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['checker'])")" \
    --output "outputs/${name}/eval_predictions.jsonl"
}

# Core structural comparison (feedback §3)
for cfg in \
  configs/experiments/exact.yaml \
  configs/experiments/accessible_reuse.yaml \
  configs/experiments/accessible_near_miss.yaml \
  configs/experiments/narrow_power.yaml \
  configs/experiments/random_noise.yaml
do
  run_one "$cfg"
done

# GRPO knobs on the most hackable accessible checker
for cfg in \
  configs/experiments/kl_high.yaml \
  configs/experiments/group_size_4.yaml \
  configs/experiments/group_size_16.yaml
do
  run_one "$cfg"
done

echo "All experiment runs finished. See outputs/"
