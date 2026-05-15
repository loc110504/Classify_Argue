# 01 Data Pipeline

## Dataset

Use `torchvision.datasets.MNIST`.

MNIST properties:

```text
train split: 60,000 images
test split: 10,000 images
classes: 10
image shape: 1 x 28 x 28
```

## Transform

Use standard tensor conversion and normalization:

```python
transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
])
```

## Train/validation/test

Use official MNIST test set for test.

Split official training set into:

```text
train: 80% = 48,000
validation: 20% = 12,000
```

Use stratified split when possible.

## Required files

Implement:

```text
src/data/mnist_datamodule.py
```

## Required functions

```python
def load_mnist_datasets(config, seed: int):
    """
    Returns:
        train_dataset
        val_dataset
        test_dataset
    """
```

```python
def build_dataloaders(config, train_dataset, val_dataset, test_dataset):
    """
    Returns:
        train_loader
        val_loader
        test_loader
    """
```

## Dataset wrapper

If using sklearn stratified indices, use `torch.utils.data.Subset`:

```python
train_subset = Subset(full_train, train_indices)
val_subset = Subset(full_train, val_indices)
```

## Acceptance checks

1. `next(iter(train_loader))[0].shape == [B, 1, 28, 28]`.
2. Labels are `torch.long`.
3. Labels range from 0 to 9.
4. Train and validation class counts are roughly balanced.
5. Test set is not used for casebase construction or training.
