# 06 Semantics and Losses

## Argumentation semantics

Initial strengths:

```text
S_0 = base scores
```

For each node `i`:

```text
rho_i^{t+1} = sum_j w(j, i) * psi_j^t
psi_i^{t+1} = ReLU(tau_i + rho_i^{t+1})
```

With matrix convention `A[i, j] = edge i -> j`:

```python
aggregation = S @ A_cb
S = relu(b_prime[None, :] + aggregation)
```

## New-case attack step

New cases only have outgoing attacks to `A_prime`, so apply them once:

```python
S = b_prime[None, :].repeat(B, 1)
S = relu(S + b_new[:, None] * A_new)
```

Then iterate over `A_cb`:

```python
for _ in range(I):
    aggregation = S @ A_cb
    S = relu(b_prime[None, :] + aggregation)
```

MNIST:

```text
I = 60
```

## Target logits

Target nodes are placed after casebase nodes:

```text
casebase nodes: 0..49
target nodes:   50..59
```

So:

```python
logits = S[:, 50:60]
```

Use logits directly in `F.cross_entropy`.

Do not apply softmax before cross entropy.

## Loss terms

### Task loss

```python
L_task = F.cross_entropy(logits, labels)
```

### Target exceptionality loss

```text
L_delta = MSE(w_succ(casebase, target), 1) + MSE(w_succ(target, casebase), 0)
```

Implementation:

```python
exc_cb_delta = exceptionality_pairwise(z_cb, z_delta, alpha)
exc_delta_cb = exceptionality_pairwise(z_delta, z_cb, alpha)
L_delta = mse(exc_cb_delta, ones) + mse(exc_delta_cb, zeros)
```

### DAG loss

```text
L_dag(A) = tr(exp(A ◦ A)) - n
```

Implementation:

```python
def dag_loss(A):
    n = A.size(0)
    return torch.trace(torch.matrix_exp(A * A)) - n
```

Apply only to `A_cb`.

### Sparsity loss

```text
L_sp(A) = sum(abs(A)) / n
```

For MNIST coefficients are 0, but implement for completeness.

## Full loss for MNIST

```python
loss = (
    L_task
    + 1.0 * L_delta
    + 0.0001 * L_dag
    + 0.0 * L_sparse_cb
    + 0.0 * L_sparse_new
)
```

## Required files

```text
src/argumentation/semantics.py
src/argumentation/losses.py
```

## Required functions

```python
def run_argumentation_semantics(b_prime, b_new, A_cb, A_new, reasoning_steps):
    """Return S_final [B, N]."""
```

```python
def target_exceptionality_loss(z_cb, z_delta, alpha):
    """Return scalar loss."""
```

```python
def dag_loss(A):
    """Return scalar DAG regularizer."""
```

```python
def sparsity_loss(A):
    """Return scalar L1 graph sparsity."""
```
