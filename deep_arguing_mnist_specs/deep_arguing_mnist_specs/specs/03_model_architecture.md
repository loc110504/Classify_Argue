# 03 Model Architecture

## Overview

The MNIST Deep Arguing model has three neural modules:

```text
1. CNN encoder
2. BaseScoreNet
3. EdgeWeightNet
```

The encoder produces a 64-dimensional embedding. The embedding is passed into both heads.

## CNN encoder

Input:

```text
[B, 1, 28, 28]
```

Architecture:

```text
Conv2d(1, 16, kernel_size=3, padding=1)
ReLU
MaxPool2d(2)

Conv2d(16, 32, kernel_size=3, padding=1)
ReLU
MaxPool2d(2)

Conv2d(32, 64, kernel_size=3, padding=1)
ReLU

AdaptiveAvgPool2d((1, 1))
Flatten
Linear(64, 64)
```

Output:

```text
[B, 64]
```

Required file:

```text
src/models/cnn_encoder.py
```

Skeleton:

```python
class MNISTCNNEncoder(nn.Module):
    def __init__(self, output_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, output_dim)

    def forward(self, x):
        h = self.conv(x)
        h = self.pool(h)
        h = torch.flatten(h, 1)
        return self.fc(h)
```

## BaseScoreNet

Purpose: output intrinsic strength/base score of each argument.

Input:

```text
[B, 64]
```

Architecture:

```text
Linear(64, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 1)
Sigmoid
```

Output:

```text
[B]
```

Range:

```text
[0, 1]
```

## EdgeWeightNet

Purpose: output latent vector used to compute pairwise exceptionality.

Input:

```text
[B, 64]
```

Architecture:

```text
Linear(64, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 128)
```

Output:

```text
[B, 128]
```

No final sigmoid or softmax.

## Required files

```text
src/models/heads.py
src/models/deep_arguing.py
src/models/baseline.py
```

## Baseline CNN

Baseline uses same encoder plus linear classifier:

```text
MNISTCNNEncoder(output_dim=64)
Linear(64, 10)
```

Use same optimizer hyperparameters as Deep Arguing.
