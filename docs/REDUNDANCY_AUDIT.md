# Repository redundancy audit (Dec 2025)

Actionable inventory of duplicate or low-value artifacts. **Do not delete** without checking README / slide references.

## Safe to ignore locally (already in `.gitignore` or regenerable)

| Item | Notes |
|------|--------|
| `__pycache__/`, `.ipynb_checkpoints/` | Build/runtime noise; remove from git if tracked |
| `slides/main.{aux,log,nav,synctex.gz}` | LaTeX by-products; rebuild with `slides/` build |
| `results/bergomi2/hillclimb/*.pt` | Ignored by `.gitignore`; sweep checkpoints |
| Experiment logs under `results/bergomi2/train*.log` | Historical; not needed for CI |

## Duplicate / overlapping training entrypoints

| Scripts | Recommendation |
|---------|----------------|
| `compare_bergomi_collocation_qmc.py` vs `compare_bergomi2_collocation_qmc.py` | Share 80% structure; optional future refactor into one module + `--model 1f\|2f`. Keep both CLIs for now. |
| `train_bergomi2.py` vs `hillclimb_bergomi2.py` | Hillclimb is architecture search; `train_bergomi2` is production train. Not redundant. |
| `notebooks/demo_all_models.ipynb` vs `demo_full.ipynb` | Overlap; prefer `demo_full` + `scripts/train_all_models.py` for long runs. Archive notebooks are legacy. |

## Checkpoint duplication

| Active (README benchmarks) | Superseded |
|----------------------------|------------|
| `checkpoints/two_d.pt`, `hd_minimal.pt`, `long_training_heston.pt`, `bergomi.pt`, `bergomi2.pt` | `checkpoints/legacy/*` — kept for regression only (`model_wrapper.LEGACY_CHECKPOINTS`) |
| | `results/bergomi*_collocation_qmc/checkpoints/` — experiment copies; regenerate via compare scripts |

## Unused benchmark code (candidates to wire or document)

| Symbol | Location | Status |
|--------|----------|--------|
| `Heston_Monte_Carlo` | `monte_carlo_pricing_tools.py` | No callers; COS is default |
| `heston_fd_european` | `grid_based_pricing_tools.py` | No callers until `train_all_models.py` FD table |
| `testing_tools.py` | `support_tools/` | Thin wrappers over `model_wrapper.run_slice_test` |

## Model code overlap

| Pattern | Files |
|---------|--------|
| BS PINN trunk + softplus head | `two_d_option_pricing.py`, `hd_option_pricing.py` — intentional fork (fixed vs variable `r,σ`) |
| Collocation sampling | Centralized in `collocation_qmc.py` + `collocation_sampling.py` (Bergomi vs BS/Heston) |

## Suggested follow-ups (not done in this pass)

1. Untrack committed `__pycache__` if present in git history.
2. Add `artifacts/` to `.gitignore` (local long-run output from `train_all_models.py`).
3. Factor Bergomi compare scripts into `scripts/_collocation_compare_common.py` if a third factor is added.