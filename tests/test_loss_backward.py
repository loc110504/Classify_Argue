import torch

from src.models.deep_arguing import DeepArguingMNIST
from src.training.trainer import compute_full_loss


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
        reasoning_steps = 2
        logsumexp_temperature = 0.025

    class loss:
        lambda_delta = 1.0
        lambda_dag = 0.0001
        lambda_sparse_cb = 0.0
        lambda_sparse_new = 0.0


def test_loss_backward_finite_grads():
    cfg = Cfg()
    model = DeepArguingMNIST(cfg)

    x = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    casebase_images = torch.randn(50, 1, 28, 28)
    casebase_labels = torch.arange(50) % 10

    outputs = model(x, casebase_images, casebase_labels)
    loss, _ = compute_full_loss(outputs, y, cfg)
    loss.backward()

    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
