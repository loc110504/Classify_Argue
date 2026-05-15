#!/usr/bin/env bash
set -e

for seed in 0 1 2 3 4
do
  echo "Running seed ${seed}"
  python -m src.main \
    --config configs/mnist_deep_arguing.yaml \
    --seed ${seed} \
    --mode train

  python -m src.main \
    --config configs/mnist_deep_arguing.yaml \
    --seed ${seed} \
    --mode test \
    --checkpoint outputs/checkpoints/best_seed${seed}.pt
done

python -m src.main \
  --config configs/mnist_deep_arguing.yaml \
  --mode aggregate \
  --seeds 0 1 2 3 4
