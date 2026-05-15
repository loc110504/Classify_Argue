# Deep Arguing MNIST Reproduction Specs

This folder contains implementation specifications for reproducing the **Deep Arguing** proposed method on **MNIST**.

The goal is to give coding agents enough structure to implement, train, test, and inspect the model without needing to repeatedly infer design details from the paper.

## What to implement

The implementation target is a PyTorch training pipeline for MNIST:

```text
MNIST image
→ CNN feature extractor
→ base score network
→ edge weight network
→ differentiable argumentation graph construction
→ iterative argumentation semantics
→ target-argument strengths
→ class prediction
```

## Reproduction target

The paper reports for MNIST:

```text
Deep Arguing macro-F1: 96.30 ± 1.22
DNN baseline macro-F1: 93.52 ± 4.80
```

Exact matching is not guaranteed because the paper does not include source code, seeds, split indices, or every preprocessing detail. A single-run macro-F1 around **94–97%** is a reasonable target for a faithful implementation.

## Recommended reading order for agents

1. `AGENT_BRIEF.md`
2. `configs/mnist_deep_arguing.yaml`
3. `specs/00_project_scope.md`
4. `specs/01_data_pipeline.md`
5. `specs/02_casebase_construction.md`
6. `specs/03_model_architecture.md`
7. `specs/04_argumentation_math.md`
8. `specs/05_graph_builder.md`
9. `specs/06_semantics_and_losses.md`
10. `specs/07_training_and_evaluation.md`
11. `specs/08_acceptance_tests.md`
12. `specs/09_reproducibility.md`
13. `specs/10_explainability_export.md`
14. `specs/11_agent_task_breakdown.md`
15. `specs/12_paper_alignment_notes.md`

## Folder layout

```text
deep_arguing_mnist_specs/
├── README.md
├── AGENT_BRIEF.md
├── CODEGEN_PROMPT.md
├── configs/
│   └── mnist_deep_arguing.yaml
├── specs/
│   ├── 00_project_scope.md
│   ├── 01_data_pipeline.md
│   ├── 02_casebase_construction.md
│   ├── 03_model_architecture.md
│   ├── 04_argumentation_math.md
│   ├── 05_graph_builder.md
│   ├── 06_semantics_and_losses.md
│   ├── 07_training_and_evaluation.md
│   ├── 08_acceptance_tests.md
│   ├── 09_reproducibility.md
│   ├── 10_explainability_export.md
│   ├── 11_agent_task_breakdown.md
│   └── 12_paper_alignment_notes.md
├── pseudo_code/
│   ├── deep_arguing_forward.py
│   ├── training_loop.py
│   └── unit_tests.py
├── scripts/
│   ├── train_mnist.sh
│   ├── eval_mnist.sh
│   └── run_5_seeds.sh
└── docs/
    └── reproduction_report_template.md
```

## Minimal command interface expected from final implementation

```bash
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode train
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode test --checkpoint outputs/checkpoints/best_seed0.pt
```

## Important conventions

- `A[i, j]` means edge **from argument i to argument j**.
- `A[i, j] > 0`: support edge.
- `A[i, j] < 0`: attack edge.
- `A[i, j] = 0`: no effective edge.
- Aggregation should use `S @ A`, so node `j` receives incoming influence from all nodes `i`.
- Target argument nodes must be ordered after casebase nodes.
- For MNIST, use 5 casebase samples per class, giving 50 casebase nodes and 10 target nodes.
