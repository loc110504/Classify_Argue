# 04 Argumentation Math

## Definitions

For MNIST:

```text
D_cb = selected casebase examples
T_delta = target arguments, one per class
A_prime = D_cb ∪ T_delta
C_N = new image to classify
```

Sizes:

```text
|D_cb| = 50
|T_delta| = 10
|A_prime| = 60
```

## Base score

Each argument has a base score:

```text
tau(C_i) = BaseScoreNet(Encoder(x_i))
```

Range:

```text
[0, 1]
```

## Exceptionality

Let:

```text
z_i = EdgeWeightNet(Encoder(x_i))
z_i ∈ R^128
```

Exceptionality from `i` to `j`:

```text
w_succ(i, j) = ReLU(mean_l(sigmoid(alpha * (z_i[l] - z_j[l])) * 2 - 1))
```

MNIST uses:

```text
alpha = 100
```

Function output:

```text
[0, 1]
```

## Edge sign

```text
same label:      support, positive edge
opposite label:  attack, negative edge
new case:        attacks irrelevant nodes, negative edge
```

## Minimality

Minimality reduces redundant edges.

For candidate edge `i -> j`, with intermediate node `k`:

```text
w_m(i, j, k) = 1 - min(w_succ(i, k), w_succ(k, j))
```

Then aggregate over a set `S` using smooth-min:

```text
smooth_min(values, t) = -t * logsumexp(-values / t)
```

MNIST uses:

```text
t = 0.025
```

Final positive edge magnitude:

```text
w_c(i, j, S) = min(w_succ(i, j), smooth_min_k_in_S(w_m(i, j, k)))
```

## Set S for minimality

For attack edges:

```text
S = nodes with same label as source i
```

For support edges:

```text
S = all A_prime nodes
```

## New-case irrelevance

New case attacks nodes irrelevant to it:

```text
w_irrelevance(N, j) = 1 - w_succ(N, j)
A_new[N, j] = -w_irrelevance(N, j)
```

## Prediction

Run argumentation semantics, then select target node with maximum final strength:

```text
prediction = argmax_c sigma(target_c)
```
