# Repository Guidelines

## Project Structure & Module Organization
This repository currently contains a specification package at `deep_arguing_mnist_specs/deep_arguing_mnist_specs/`.
- `specs/`: authoritative implementation requirements (`00` to `12`).
- `pseudo_code/`: reference logic for forward pass, training loop, and unit tests.
- `configs/mnist_deep_arguing.yaml`: default experiment configuration.
- `scripts/`: command wrappers for train, test, and 5-seed runs.
- `docs/`: reporting template for reproducibility notes.

Target runtime code is expected under `src/` (for example `src/data`, `src/models`, `src/argumentation`, `src/training`, `src/utils`, `src/main.py`) per the specs.

## Build, Test, and Development Commands
Install dependencies:
```bash
pip install -r deep_arguing_mnist_specs/deep_arguing_mnist_specs/requirements.txt
```
Train one seed:
```bash
cd deep_arguing_mnist_specs/deep_arguing_mnist_specs && bash scripts/train_mnist.sh
```
Evaluate one seed:
```bash
bash scripts/eval_mnist.sh
```
Run all 5 seeds + aggregation:
```bash
bash scripts/run_5_seeds.sh
```
Direct interface expected by specs:
```bash
python -m src.main --config configs/mnist_deep_arguing.yaml --seed 0 --mode train
```

## Coding Style & Naming Conventions
- Python: 4-space indentation, PEP 8 naming (`snake_case` functions, `PascalCase` classes, `UPPER_SNAKE_CASE` constants).
- Keep tensor shape assumptions explicit in docstrings/comments.
- Preserve graph convention: `A[i, j]` is edge from `i` to `j`, and aggregate with `S @ A`.
- Prefer small, testable modules matching spec sections.

## Testing Guidelines
Use `pytest` for unit/integration tests once `src/` is implemented.
- Place tests in `tests/` mirroring `src/` paths.
- Name files `test_<module>.py` and cases `test_<behavior>()`.
- Minimum gate: acceptance checks from `specs/08_acceptance_tests.md` and no NaN/Inf during training.

## Commit & Pull Request Guidelines
Git history is not available in this snapshot, so use Conventional Commits by default:
- `feat:`, `fix:`, `refactor:`, `test:`, `docs:`.

PRs should include:
- Purpose and scope.
- Spec sections touched (for example `specs/05_graph_builder.md`).
- Repro steps and key outputs (metrics, checkpoints, or logs).
- Any config changes and backward-compatibility impact.

## Security & Configuration Tips
- Do not commit datasets, large checkpoints, or secrets.
- Keep paths/configurable values in YAML configs, not hardcoded.
- Ensure deterministic runs via explicit `--seed` usage.
