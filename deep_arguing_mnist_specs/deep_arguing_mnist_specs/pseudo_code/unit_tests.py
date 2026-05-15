"""
Pseudo-code acceptance tests for Deep Arguing MNIST implementation.
Adapt names/imports to actual codebase.
"""

import torch


def test_encoder_shape(encoder):
    x = torch.randn(8, 1, 28, 28)
    h = encoder(x)
    assert h.shape == (8, 64)


def test_base_score(base_score_net):
    h = torch.randn(8, 64)
    b = base_score_net(h)
    assert b.shape == (8,)
    assert torch.isfinite(b).all()
    assert b.min() >= 0
    assert b.max() <= 1


def test_edge_weight(edge_weight_net):
    h = torch.randn(8, 64)
    z = edge_weight_net(h)
    assert z.shape == (8, 128)
    assert torch.isfinite(z).all()


def test_exceptionality(exceptionality_pairwise):
    z1 = torch.randn(5, 128)
    z2 = torch.randn(7, 128)
    exc = exceptionality_pairwise(z1, z2, alpha=100)
    assert exc.shape == (5, 7)
    assert torch.isfinite(exc).all()
    assert exc.min() >= 0
    assert exc.max() <= 1


def test_graph_builder(build_A_cb, build_A_new):
    z_prime = torch.randn(60, 128)
    labels_prime = torch.arange(60) % 10
    A_cb = build_A_cb(z_prime, labels_prime, alpha=100, temperature=0.025)
    assert A_cb.shape == (60, 60)
    assert torch.isfinite(A_cb).all()
    assert torch.allclose(torch.diag(A_cb), torch.zeros(60))

    for i in range(60):
        for j in range(60):
            if i == j:
                continue
            if labels_prime[i] == labels_prime[j]:
                assert A_cb[i, j] >= 0
            else:
                assert A_cb[i, j] <= 0

    z_new = torch.randn(8, 128)
    A_new = build_A_new(z_new, z_prime, alpha=100)
    assert A_new.shape == (8, 60)
    assert torch.isfinite(A_new).all()
    assert A_new.max() <= 0
    assert A_new.min() >= -1


def test_semantics(run_argumentation_semantics):
    b_prime = torch.rand(60)
    b_new = torch.rand(8)
    A_cb = torch.randn(60, 60).clamp(-1, 1)
    A_cb.fill_diagonal_(0)
    A_new = -torch.rand(8, 60)
    S = run_argumentation_semantics(b_prime, b_new, A_cb, A_new, reasoning_steps=60)
    assert S.shape == (8, 60)
    assert torch.isfinite(S).all()
    assert S.min() >= 0


def test_full_forward(model):
    x = torch.randn(8, 1, 28, 28)
    casebase_images = torch.randn(50, 1, 28, 28)
    casebase_labels = torch.arange(50) % 10
    outputs = model(x, casebase_images, casebase_labels)
    assert outputs["logits"].shape == (8, 10)
    assert outputs["A_cb"].shape == (60, 60)
    assert outputs["A_new"].shape == (8, 60)
    assert torch.isfinite(outputs["logits"]).all()
