# 05 Graph Builder

## Graph components

Construct two adjacency matrices:

```text
A_cb:  [N, N], edges among A_prime nodes
A_new: [B, N], edges from new batch images to A_prime nodes
```

Where:

```text
N = 60
B = batch size
```

## Orientation

Use this convention everywhere:

```text
A[i, j] = edge from argument i to argument j
```

Then aggregation is:

```python
aggregation = S @ A
```

because:

```text
aggregation[:, j] = sum_i S[:, i] * A[i, j]
```

## Build A_cb

Inputs:

```text
z_prime:      [60, 128]
labels_prime: [60]
alpha:        100
t:            0.025
```

Steps:

```text
1. Compute pairwise exceptionality exc[i, j].
2. Compute support magnitudes with support minimality.
3. Compute attack magnitudes with attack minimality.
4. For every i != j:
   - if labels[i] == labels[j], A_cb[i, j] = +support_magnitude[i, j]
   - else, A_cb[i, j] = -attack_magnitude[i, j]
5. Set diagonal to 0.
```

## Build A_new

Inputs:

```text
z_new:   [B, 128]
z_prime: [60, 128]
alpha:   100
```

Steps:

```text
1. Compute exc_new[b, j] = w_succ(new_b, prime_j).
2. irrelevance[b, j] = 1 - exc_new[b, j].
3. A_new[b, j] = -irrelevance[b, j].
```

## Required files

```text
src/argumentation/exceptionality.py
src/argumentation/minimality.py
src/argumentation/graph_builder.py
```

## Required functions

```python
def exceptionality_pairwise(z_a, z_b, alpha, clamp_diff=True, clip_value=30.0):
    """Return [M, N] exceptionality matrix."""
```

```python
def smooth_min(values, temperature, dim=-1, clamp=True):
    """Return smooth-min over a dimension."""
```

```python
def compute_wc_matrix(exc, labels, edge_type, temperature):
    """Return non-negative edge magnitude matrix [N, N]."""
```

```python
def build_A_cb(z_prime, labels_prime, alpha, temperature):
    """Return signed adjacency matrix [N, N]."""
```

```python
def build_A_new(z_new, z_prime, alpha):
    """Return signed new-case attack matrix [B, N]."""
```

## Implementation note

Since `N=60`, a loop-based `compute_wc_matrix` is acceptable for correctness. Vectorize later if needed.
