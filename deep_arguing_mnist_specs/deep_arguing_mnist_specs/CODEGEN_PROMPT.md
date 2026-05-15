# Codegen Prompt for Coding Agent

Implement a PyTorch project from the specification files in this folder.

## Requirements

- Follow the configuration in `configs/mnist_deep_arguing.yaml`.
- Use the repository structure specified in `specs/00_project_scope.md`.
- Implement all modules described in `specs/01_data_pipeline.md` through `specs/10_explainability_export.md`.
- Add unit tests matching `specs/08_acceptance_tests.md`.
- Add clear logging and checkpointing.
- Final project must support:

```bash
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode train
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode test --checkpoint outputs/checkpoints/best_seed0.pt
```

## Constraints

- Use PyTorch.
- Use torchvision for MNIST.
- Use scikit-learn for KMeans and metrics.
- Keep graph orientation as `A[i, j] = edge from i to j`.
- Do not put KMeans inside the batch training loop.
- Do not apply softmax before CrossEntropyLoss.
- Make all argumentation operations differentiable during forward pass.
- Ensure model returns debug tensors needed for losses and graph export.

## Priority

Correctness first, optimization second.

Since MNIST graph size is small (`N=60`), a clear implementation with small loops is acceptable for minimality. Vectorization can be added later.
