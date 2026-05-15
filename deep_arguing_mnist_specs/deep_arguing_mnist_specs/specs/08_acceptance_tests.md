# 08 Acceptance Tests

Implement these tests before running long training.

## 1. Encoder shape

```python
x = torch.randn(8, 1, 28, 28)
h = encoder(x)
assert h.shape == (8, 64)
```

## 2. Base score shape and range

```python
h = torch.randn(8, 64)
b = base_score_net(h)
assert b.shape == (8,)
assert torch.isfinite(b).all()
assert b.min() >= 0
assert b.max() <= 1
```

## 3. Edge latent shape

```python
h = torch.randn(8, 64)
z = edge_weight_net(h)
assert z.shape == (8, 128)
assert torch.isfinite(z).all()
```

## 4. Exceptionality shape and range

```python
z1 = torch.randn(5, 128)
z2 = torch.randn(7, 128)
exc = exceptionality_pairwise(z1, z2, alpha=100)
assert exc.shape == (5, 7)
assert torch.isfinite(exc).all()
assert exc.min() >= 0
assert exc.max() <= 1
```

## 5. A_cb shape

```python
z_prime = torch.randn(60, 128)
labels_prime = torch.arange(60) % 10
A_cb = build_A_cb(z_prime, labels_prime, alpha=100, temperature=0.025)
assert A_cb.shape == (60, 60)
assert torch.isfinite(A_cb).all()
```

## 6. A_cb diagonal zero

```python
assert torch.allclose(torch.diag(A_cb), torch.zeros(60, device=A_cb.device))
```

## 7. Support and attack signs

```python
for i in range(60):
    for j in range(60):
        if i == j:
            continue
        if labels_prime[i] == labels_prime[j]:
            assert A_cb[i, j] >= 0
        else:
            assert A_cb[i, j] <= 0
```

## 8. A_new shape and sign

```python
z_new = torch.randn(8, 128)
A_new = build_A_new(z_new, z_prime, alpha=100)
assert A_new.shape == (8, 60)
assert torch.isfinite(A_new).all()
assert A_new.max() <= 0
assert A_new.min() >= -1
```

## 9. Semantics output

```python
b_prime = torch.rand(60)
b_new = torch.rand(8)
S = run_argumentation_semantics(b_prime, b_new, A_cb, A_new, reasoning_steps=60)
assert S.shape == (8, 60)
assert torch.isfinite(S).all()
assert S.min() >= 0
```

## 10. Full forward logits

```python
x = torch.randn(8, 1, 28, 28)
casebase_images = torch.randn(50, 1, 28, 28)
casebase_labels = torch.arange(50) % 10
outputs = model(x, casebase_images, casebase_labels)
assert outputs["logits"].shape == (8, 10)
assert torch.isfinite(outputs["logits"]).all()
```

## 11. Loss backward

```python
y = torch.randint(0, 10, (8,))
loss = compute_full_loss(outputs, y)
loss.backward()
for p in model.parameters():
    if p.grad is not None:
        assert torch.isfinite(p.grad).all()
```

## 12. One mini training step

```python
optimizer.zero_grad()
outputs = model(x, casebase_images, casebase_labels)
loss = compute_full_loss(outputs, y)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
optimizer.step()
```

This should complete without NaN or shape errors.
