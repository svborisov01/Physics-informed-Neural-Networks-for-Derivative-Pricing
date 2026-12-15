# Bergomi 2F collocation: MC vs scrambled Sobol

- epochs: `1000`
- N_pde / N_boundary: `3500` / `1200`
- architecture: depth `4`, width `96`, feature_set `v1b`
- eval paths (MC): `40000`
- shared MC anchor: `True` (paths=`20000`)

## Training

| method | best loss | best epoch | wall time (s) |
|---|---:|---:|---:|
| `mc` | 4.399454e-04 | 615 | 168.4 |
| `sobol` | 3.768969e-04 | 862 | 173.4 |

## Price error vs MC (absolute)

| market | method | RMSE | MAE | L∞ | rel RMSE |
|---|---|---:|---:|---:|---:|
| baseline | `mc` | 0.193045 | 0.168225 | 0.335850 | 0.034260 |
| baseline | `sobol` | 0.192445 | 0.165934 | 0.345626 | 0.041649 |
| strong_vovol | `mc` | 0.505289 | 0.407031 | 0.991426 | 0.053876 |
| strong_vovol | `sobol` | 0.441293 | 0.372131 | 0.890443 | 0.054332 |
| strong_neg_skew | `mc` | 0.312088 | 0.274461 | 0.555562 | 0.059741 |
| strong_neg_skew | `sobol` | 0.303016 | 0.268334 | 0.508149 | 0.071065 |
| near_bs | `mc` | 0.074995 | 0.046342 | 0.240890 | 0.023969 |
| near_bs | `sobol` | 0.073102 | 0.044914 | 0.235126 | 0.023945 |

## Aggregate (mean over markets)

- `mc`: mean abs RMSE = **0.271354**, mean rel RMSE = **0.042962**
- `sobol`: mean abs RMSE = **0.252464**, mean rel RMSE = **0.047748**

## Takeaway

Same init seed / architecture / MC-anchor grid; only PDE/BC collocation sampling differs.

- Scrambled Sobol reached a lower best training loss (`3.77e-4` vs `4.40e-4`).
- Absolute pricing error improved on all four markets (mean abs RMSE 0.271 → 0.252), with the largest gain on `strong_vovol`.
- Mean relative RMSE is slightly worse for Sobol (0.043 → 0.048), driven by `baseline` / `strong_neg_skew`.
