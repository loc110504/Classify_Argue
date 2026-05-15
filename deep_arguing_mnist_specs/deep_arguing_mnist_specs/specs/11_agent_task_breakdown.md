# 11 Agent Task Breakdown

Use this task list to guide coding agents.

## Phase 1: Infrastructure

- [ ] Create repository structure.
- [ ] Implement YAML config loader.
- [ ] Implement seed utility.
- [ ] Implement logging utility.
- [ ] Implement checkpoint save/load utility.

## Phase 2: Data

- [ ] Implement MNIST loading.
- [ ] Implement stratified train/validation split.
- [ ] Implement dataloaders.
- [ ] Verify tensor shapes and label ranges.

## Phase 3: Neural modules

- [ ] Implement MNISTCNNEncoder.
- [ ] Implement BaseScoreNet.
- [ ] Implement EdgeWeightNet.
- [ ] Implement BaselineCNN.
- [ ] Run shape tests.

## Phase 4: Argumentation math

- [ ] Implement exceptionality_pairwise.
- [ ] Implement smooth_min.
- [ ] Implement compute_wc_matrix.
- [ ] Implement build_A_cb.
- [ ] Implement build_A_new.
- [ ] Run graph shape/sign tests.

## Phase 5: Semantics and losses

- [ ] Implement run_argumentation_semantics.
- [ ] Implement target_exceptionality_loss.
- [ ] Implement dag_loss.
- [ ] Implement sparsity_loss.
- [ ] Run backward test.

## Phase 6: DeepArguingMNIST model

- [ ] Implement forward pass.
- [ ] Return logits and debug tensors.
- [ ] Verify full forward shape.
- [ ] Verify CE loss works.

## Phase 7: Casebase

- [ ] Implement encoder feature extraction over dataset.
- [ ] Implement per-class K-Means.
- [ ] Select nearest samples.
- [ ] Save selected indices/images/labels.

## Phase 8: Training

- [ ] Implement trainer.
- [ ] Implement validation.
- [ ] Implement checkpointing.
- [ ] Train for 1 epoch smoke test.
- [ ] Train full 10 epochs.

## Phase 9: Evaluation

- [ ] Implement test mode.
- [ ] Implement metrics.
- [ ] Save test JSON.
- [ ] Implement 5-seed runner.

## Phase 10: Explainability

- [ ] Implement graph JSON export.
- [ ] Implement optional PNG visualization.
- [ ] Export at least 5 test-sample explanations.

## Definition of done

- [ ] All acceptance tests pass.
- [ ] One full training run completes.
- [ ] Best checkpoint loads correctly.
- [ ] Test macro-F1 is reported.
- [ ] 5-seed script runs.
- [ ] README documents reproduction steps.
