# Bergomi 1F collocation: MC vs scrambled Sobol

- epochs: `1200`
- N_pde / N_boundary: `4000` / `1500`
- architecture: depth `4`, width `128`
- eval paths (QMC+ADD): `65536`

## Training

| method | best loss | best epoch | wall time (s) |
|---|---:|---:|---:|
| `mc` | 7.435631e-04 | 1052 | 155.1 |
| `sobol` | 6.060265e-04 | 916 | 154.4 |

## Price error vs QMC+ADD (absolute)

| smile | method | RMSE | MAE | L∞ | rel RMSE |
|---|---|---:|---:|---:|---:|
| baseline | `mc` | 0.272892 | 0.220848 | 0.554677 | 0.050192 |
| baseline | `sobol` | 0.252895 | 0.196199 | 0.768295 | 0.100192 |
| strong_vovol | `mc` | 0.354620 | 0.314328 | 0.624751 | 0.178075 |
| strong_vovol | `sobol` | 0.652195 | 0.503633 | 1.836446 | 0.309463 |
| strong_neg_skew | `mc` | 0.492924 | 0.394131 | 0.987215 | 0.053429 |
| strong_neg_skew | `sobol` | 0.421909 | 0.370347 | 0.699357 | 0.086490 |
| near_bs | `mc` | 0.036782 | 0.015756 | 0.171177 | 0.033818 |
| near_bs | `sobol` | 0.042313 | 0.025183 | 0.172643 | 0.034909 |

## Aggregate (mean over smiles)

- `mc`: mean abs RMSE = **0.289304**, mean rel RMSE = **0.078878**
- `sobol`: mean abs RMSE = **0.342328**, mean rel RMSE = **0.132764**

## Takeaway

Same init seed / architecture / loss weights; only collocation sampling differs.

- Scrambled Sobol reached a slightly lower best training loss (`6.06e-4` vs `7.44e-4`).
- On held-out QMC+ADD pricing, Sobol helped `baseline` RMSE and `strong_neg_skew`, but degraded `strong_vovol` sharply (RMSE 0.35 → 0.65) and slightly hurt `near_bs`.
- Mean abs RMSE therefore favors MC in this 1200-epoch setup. Default collocation remains `mc`; pass `collocation_method="sobol"` to opt in.
