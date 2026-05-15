# 12 Paper Alignment Notes

This file records how the implementation spec aligns with the attached paper.

## Directly taken from paper

### MNIST architecture

- CNN feature extractor.
- Three convolution layers.
- Channels: 16, 32, 64.
- Kernel size: 3.
- Padding: 1.
- ReLU after each conv.
- Max-pooling after first two conv layers.
- Global average pooling.
- Linear layer to 64-dimensional embedding.
- Base score and edge weight networks are four-layer MLPs with three hidden layers of 64 neurons.
- Edge weight output dimension: 128.

### MNIST hyperparameters

```text
lr = 0.003
epochs = 10
batch size = 256
gradient max norm = 3.0
weight decay = 0.001
lambda_delta = 1.0
lambda_dag = 0.0001
lambda_sp = 0.0
lambda_sp_new = 0.0
alpha = 100
clusters per class = 5
reasoning iterations I = 60
LogSumExp temperature t = 0.025
```

### Training method

- Use AdamW.
- Train end-to-end with argumentation module.
- Use K-Means for casebase construction.
- Use cross entropy as task loss.
- Use target exceptionality loss.
- Use DAG loss on A_cb.
- Use sparsity losses, though coefficients are zero for MNIST.

### Graph construction

- Casebase and target arguments form A_prime.
- New case is added during prediction.
- Same-label arguments support.
- Different-label arguments attack.
- New case attacks irrelevant cases.
- Edge weights are computed from exceptionality and minimality.

### Prediction

- Run gradual argumentation semantics.
- Select class whose target argument has highest final strength.

## Implementation decisions not fully specified by paper

### Target arguments for images

The paper states target argument characterisation is the mean average of casebase characterisation. For images, this spec uses the mean casebase **embedding** as target characterisation:

```python
h_delta = h_cb.mean(dim=0).repeat(num_classes, 1)
```

This avoids constructing synthetic raw average MNIST images. It is the most natural implementation when characterisations are neural embeddings.

### Casebase pretraining

The paper does not explicitly state that MNIST CNN was pretrained before K-Means. This spec supports both:

```text
random_encoder
pretrained_encoder
```

The recommended practical default is `pretrained_encoder` for stable K-Means selection.

### Numerical clamps

This spec suggests clamping `alpha * diff` before sigmoid and clamping smooth-min outputs. These are numerical safety measures and can be disabled through config.

## Expected performance

Paper reports:

```text
MNIST Deep Arguing macro-F1: 96.30 ± 1.22
MNIST DNN baseline macro-F1: 93.52 ± 4.80
```

Implementation should aim for roughly 94–97% macro-F1 for Deep Arguing.
