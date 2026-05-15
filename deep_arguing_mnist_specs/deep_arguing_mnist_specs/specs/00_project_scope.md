# 00 Project Scope

## Objective

Implement a complete PyTorch reproduction of **Deep Arguing** for MNIST.

The implementation must be able to:

1. Download/load MNIST.
2. Split the training set into train/validation.
3. Build a compact casebase using K-Means.
4. Construct differentiable argumentation graphs.
5. Train Deep Arguing end-to-end.
6. Evaluate on validation and test splits.
7. Run multiple seeds and report mean ± standard deviation.
8. Optionally export explanation graphs.

## Repository structure to create

```text
src/
├── data/
│   ├── mnist_datamodule.py
│   └── casebase.py
├── models/
│   ├── cnn_encoder.py
│   ├── heads.py
│   ├── baseline.py
│   └── deep_arguing.py
├── argumentation/
│   ├── exceptionality.py
│   ├── minimality.py
│   ├── graph_builder.py
│   ├── semantics.py
│   └── losses.py
├── training/
│   ├── trainer.py
│   ├── evaluate.py
│   └── metrics.py
├── utils/
│   ├── seed.py
│   ├── checkpoint.py
│   ├── config.py
│   └── logging.py
└── main.py
```

## External dependencies

```text
torch
torchvision
numpy
scikit-learn
tqdm
pyyaml
matplotlib
networkx optional for graph export
```

## Deliverables

Final implementation should produce:

```text
outputs/
├── checkpoints/
│   ├── best_seed0.pt
│   └── last_seed0.pt
├── logs/
│   ├── train_seed0.jsonl
│   └── test_seed0.json
└── graphs/
    └── explanation_sample_*.json optional
```

## Required CLI

```bash
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode train
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode test --checkpoint outputs/checkpoints/best_seed0.pt
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode train_baseline
```

## Method summary

For each batch:

```text
1. Encode casebase images and batch images.
2. Build target arguments from mean casebase embedding.
3. Compute base scores for casebase + target arguments and new images.
4. Compute edge latent vectors.
5. Build A_cb among casebase + target arguments.
6. Build A_new from new images to A_prime.
7. Run iterative argumentation semantics.
8. Extract target node strengths as logits.
9. Compute full loss.
10. Backpropagate through all differentiable graph operations.
```
