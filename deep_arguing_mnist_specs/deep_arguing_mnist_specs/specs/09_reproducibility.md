# 09 Reproducibility

## Seeds

Run 5 seeds:

```text
0, 1, 2, 3, 4
```

## Seed setup

Implement:

```text
src/utils/seed.py
```

Function:

```python
def set_seed(seed: int, deterministic: bool = True):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

## Reporting

For each seed, save:

```text
outputs/logs/test_seed{seed}.json
```

Fields:

```json
{
  "seed": 0,
  "test_accuracy": 0.0,
  "test_macro_f1": 0.0,
  "per_class_f1": [],
  "confusion_matrix": []
}
```

After 5 seeds, aggregate:

```text
macro_f1_mean
macro_f1_std
accuracy_mean
accuracy_std
```

## Expected final report format

```text
MNIST Deep Arguing
accuracy: XX.XX ± YY.YY
macro-F1: XX.XX ± YY.YY
```

## Reproduction caveats

Exact paper numbers may not match because:

1. Paper does not provide code.
2. Paper does not provide exact seeds.
3. Paper does not provide exact split indices.
4. K-Means initialization may vary.
5. Pretraining mode may differ from paper.
6. Numerical details such as clamp/float precision can change results.

## Recommended practical setup

Use:

```yaml
casebase.build_with.mode: pretrained_encoder
casebase.build_with.pretrain_epochs: 2
```

Then run 5 seeds.
