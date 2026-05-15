#!/usr/bin/env bash
set -e

python -m src.main \
  --config configs/mnist_deep_arguing.yaml \
  --seed 0 \
  --mode train
