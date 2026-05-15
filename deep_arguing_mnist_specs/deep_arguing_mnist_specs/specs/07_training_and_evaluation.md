# 07 Training and Evaluation

## Optimizer

Use AdamW:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.003,
    weight_decay=0.001,
)
```

## Batch size

```text
batch_size = 256
```

## Epochs

```text
epochs = 10
```

## Gradient clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
```

## Training loop

For each epoch:

```text
1. Set model.train().
2. Iterate over train_loader.
3. Move batch and fixed casebase tensors to device.
4. Forward model.
5. Compute full loss.
6. Backward.
7. Clip gradients.
8. Optimizer step.
9. Log losses.
10. Validate at epoch end.
11. Save best checkpoint by validation macro-F1.
```

## Evaluation loop

For validation/test:

```text
1. Set model.eval().
2. Disable gradient.
3. Forward all batches.
4. Collect predictions.
5. Compute accuracy, macro-F1, per-class F1, confusion matrix.
```

## Required files

```text
src/training/trainer.py
src/training/evaluate.py
src/training/metrics.py
```

## Metrics

Use sklearn:

```python
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
```

Compute:

```python
accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average="macro")
per_class_f1 = f1_score(y_true, y_pred, average=None)
cm = confusion_matrix(y_true, y_pred)
```

## Checkpoint fields

Save:

```python
{
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "casebase_images": casebase_images.cpu(),
    "casebase_labels": casebase_labels.cpu(),
    "config": config,
    "best_val_macro_f1": best_val_macro_f1,
}
```

## Expected logging fields

Each epoch log should include:

```text
epoch
train_loss
train_loss_task
train_loss_delta
train_loss_dag
train_loss_sp_cb
train_loss_sp_new
val_accuracy
val_macro_f1
mean_abs_A_cb
mean_abs_A_new
num_edges_abs_gt_0.25
checkpoint_path
```
