# 02 Casebase Construction

## Purpose

The casebase is a compact subset of labelled examples used as argument nodes.

For MNIST:

```text
clusters_per_class = 5
num_classes = 10
casebase size = 50
```

## Construction method

Use K-Means clustering per class.

Algorithm:

```text
1. Run encoder over all training samples.
2. Group feature vectors by label.
3. For each class c:
   3.1 Run KMeans with k=5.
   3.2 For each cluster center, find nearest feature vector.
   3.3 Select the corresponding original sample as a casebase argument.
4. Concatenate selected samples from all classes.
```

## Required file

```text
src/data/casebase.py
```

## Required function

```python
def build_casebase_kmeans(
    dataset,
    encoder,
    num_classes: int,
    clusters_per_class: int,
    device,
    batch_size: int = 512,
    num_workers: int = 4,
):
    """
    Returns dictionary:
        images: Tensor[K, 1, 28, 28]
        labels: Tensor[K]
        indices: List[int]
        features: Tensor[K, 64]

    K = num_classes * clusters_per_class
    """
```

## Encoder mode

There are two modes.

### Mode A: random encoder

Use the randomly initialized encoder to extract features and select casebase.

### Mode B: pretrained encoder

Pretrain a normal CNN classifier for 1–3 epochs, then use its encoder to build the casebase.

Recommended default:

```yaml
casebase.build_with.mode: pretrained_encoder
casebase.build_with.pretrain_epochs: 2
```

Reason: the paper does not specify MNIST pretraining, but using a weakly pretrained encoder usually makes K-Means casebase selection more stable.

## Important constraints

- Do not run K-Means inside every training batch.
- Build casebase once before Deep Arguing training.
- Keep selected casebase image tensors fixed during training.
- Casebase embeddings are recomputed every forward pass because encoder weights change.

## Output ordering

Return casebase ordered by class, then cluster:

```text
class 0: 5 samples
class 1: 5 samples
...
class 9: 5 samples
```

This makes debugging easier.
