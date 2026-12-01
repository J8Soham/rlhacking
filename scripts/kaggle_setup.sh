#!/usr/bin/env bash
# Install / upgrade deps on a Kaggle GPU notebook before training.
# Kaggle ships an old torchao that breaks recent transformers/TRL.
set -euo pipefail

pip install -U "torchao>=0.16.0"
pip install -e .

echo "Setup done. torchao=$(python -c 'import torchao; print(torchao.__version__)')"
