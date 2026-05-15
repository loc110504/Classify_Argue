# Reproduction Report: Deep Arguing on MNIST

## Environment

```text
OS:
Python version:
PyTorch version:
CUDA version:
GPU:
CPU:
RAM:
```

## Configuration

```text
Dataset: MNIST
Train/val split: 80/20 official train split
Test set: official MNIST test split
Casebase: K-Means, 5 clusters/class
Casebase size: 50
Target arguments: 10
Total A_prime nodes: 60
```

## Model

```text
Encoder: CNN, channels 16/32/64, output dim 64
BaseScoreNet: MLP 64-64-64-1 + sigmoid
EdgeWeightNet: MLP 64-64-64-128
```

## Hyperparameters

```text
lr: 0.003
epochs: 10
batch size: 256
optimizer: AdamW
weight decay: 0.001
grad clip: 3.0
alpha: 100
reasoning steps: 60
LogSumExp temperature: 0.025
lambda_delta: 1.0
lambda_dag: 0.0001
lambda_sp: 0.0
lambda_sp_new: 0.0
```

## Single-seed result

| Seed | Best Val Macro-F1 | Test Accuracy | Test Macro-F1 |
|---:|---:|---:|---:|
| 0 | | | |

## Five-seed result

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | | |
| Macro-F1 | | |

## Paper comparison

```text
Paper MNIST Deep Arguing macro-F1: 96.30 ± 1.22
```

## Notes

Document any deviations from paper:

- Casebase built with random encoder or pretrained encoder?
- Any numerical clamp used?
- Any split difference?
- Any architecture difference?

## Failure analysis

If reproduction underperforms, inspect:

1. Casebase quality.
2. Target logits distribution.
3. A_cb sign correctness.
4. DAG loss magnitude.
5. Whether logits collapse to constant target strengths.
6. Whether exceptionality saturates due to alpha=100.
