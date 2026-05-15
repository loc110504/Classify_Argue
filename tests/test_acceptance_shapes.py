import torch

from src.argumentation.exceptionality import exceptionality_pairwise
from src.argumentation.graph_builder import build_A_cb, build_A_new
from src.argumentation.semantics import run_argumentation_semantics
from src.models.cnn_encoder import MNISTCNNEncoder
from src.models.deep_arguing import DeepArguingMNIST
from src.models.heads import BaseScoreNet, EdgeWeightNet


class Cfg:
    class model:
        num_classes = 10
        feature_dim = 64

        class cnn_encoder:
            in_channels = 1
            conv_channels = [16, 32, 64]

        class base_score_net:
            input_dim = 64
            hidden_dims = [64, 64, 64]

        class edge_weight_net:
            input_dim = 64
            hidden_dims = [64, 64, 64]
            output_dim = 128

    class argumentation:
        alpha = 100.0
        reasoning_steps = 5
        logsumexp_temperature = 0.025


def test_shapes_and_ranges():
    encoder = MNISTCNNEncoder(output_dim=64)
    base_score_net = BaseScoreNet()
    edge_weight_net = EdgeWeightNet()

    x = torch.randn(8, 1, 28, 28)
    h = encoder(x)
    assert h.shape == (8, 64)

    b = base_score_net(torch.randn(8, 64))
    assert b.shape == (8,)
    assert torch.isfinite(b).all()
    assert b.min() >= 0 and b.max() <= 1

    z = edge_weight_net(torch.randn(8, 64))
    assert z.shape == (8, 128)

    exc = exceptionality_pairwise(torch.randn(5, 128), torch.randn(7, 128), alpha=100)
    assert exc.shape == (5, 7)
    assert exc.min() >= 0 and exc.max() <= 1

    z_prime = torch.randn(60, 128)
    labels_prime = torch.arange(60) % 10
    A_cb = build_A_cb(z_prime, labels_prime, alpha=100, temperature=0.025)
    assert A_cb.shape == (60, 60)
    assert torch.allclose(torch.diag(A_cb), torch.zeros(60))

    z_new = torch.randn(8, 128)
    A_new = build_A_new(z_new, z_prime, alpha=100)
    assert A_new.shape == (8, 60)
    assert A_new.max() <= 0 and A_new.min() >= -1

    S = run_argumentation_semantics(torch.rand(60), torch.rand(8), A_cb, A_new, reasoning_steps=5)
    assert S.shape == (8, 60)
    assert S.min() >= 0


def test_full_forward_logits():
    cfg = Cfg()
    model = DeepArguingMNIST(cfg)
    x = torch.randn(8, 1, 28, 28)
    casebase_images = torch.randn(50, 1, 28, 28)
    casebase_labels = torch.arange(50) % 10
    outputs = model(x, casebase_images, casebase_labels)
    assert outputs["logits"].shape == (8, 10)
    assert torch.isfinite(outputs["logits"]).all()
