# Agent Brief: Implement Deep Arguing on MNIST

You are implementing a PyTorch reproduction of the proposed method **Deep Arguing** on MNIST.

## Core idea

Deep Arguing does not classify an image by directly applying a linear classification layer. Instead, it constructs a differentiable argumentation graph:

- Each selected training sample in the casebase is an argument.
- Each class has a target argument.
- Same-label arguments support each other.
- Different-label arguments attack each other.
- A new image attacks irrelevant casebase/target arguments.
- Iterative argumentation semantics updates argument strengths.
- The target argument with the highest final strength is the predicted class.

## Implementation target

Build a complete reproducible codebase with:

```text
src/
├── data/
├── models/
├── argumentation/
├── training/
├── utils/
└── main.py
```

## Must implement

1. MNIST train/validation/test loading.
2. CNN feature extractor for MNIST.
3. Base score MLP.
4. Edge weight MLP.
5. K-Means casebase construction.
6. Target argument construction.
7. Exceptionality function.
8. Minimality logic.
9. Argumentation graph construction.
10. New-case irrelevance attacks.
11. Iterative differentiable semantics.
12. Loss terms.
13. Training loop.
14. Validation and test evaluation.
15. 5-seed runner.
16. Optional graph export for explanations.

## Main hyperparameters for MNIST

```text
lr = 0.003
epochs = 10
batch_size = 256
grad_clip_max_norm = 3.0
weight_decay = 0.001
alpha = 100
clusters_per_class = 5
reasoning_steps = 60
logsumexp_temperature = 0.025
lambda_delta = 1.0
lambda_dag = 0.0001
lambda_sparse_cb = 0.0
lambda_sparse_new = 0.0
```

## Key shapes

```text
B = batch size = 256
C = number of classes = 10
K = casebase size = 10 * 5 = 50
T = target arguments = 10
N = K + T = 60
D_h = feature embedding dim = 64
D_z = edge latent dim = 128
```

```text
x_batch:        [B, 1, 28, 28]
casebase_imgs:  [50, 1, 28, 28]
h_new:          [B, 64]
h_cb:           [50, 64]
h_delta:        [10, 64]
h_prime:        [60, 64]
z_prime:        [60, 128]
z_new:          [B, 128]
b_prime:        [60]
b_new:          [B]
A_cb:           [60, 60]
A_new:          [B, 60]
S_final:        [B, 60]
logits:         [B, 10]
```

## Most important implementation convention

Use:

```python
A[i, j] = edge from i to j
aggregation = S @ A
```

This gives:

```python
aggregation[:, j] = sum_i S[:, i] * A[i, j]
```

which is the incoming influence for node `j`.

## Success criteria

The implementation is successful if:

1. Unit tests in `specs/08_acceptance_tests.md` pass.
2. Training runs for 10 epochs without NaN/Inf.
3. Test macro-F1 reaches roughly 94–97% in a single seed after reasonable tuning.
4. Multi-seed reporting produces mean ± std.
5. Optional graph export produces support/attack/irrelevance edges.
