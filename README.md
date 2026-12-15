# Physics-Informed Neural Networks for Derivative Pricing

PINNs for European option pricing in log-moneyness space \(x=\log(S/K)\),
with normalized prices \(u=V/K\). Models range from constant-vol Black–Scholes
to one- and two-factor Bergomi forward-variance dynamics.

## Test results

Numbers below are from the shipped checkpoints under `checkpoints/`,
reproduced via `support_tools.model_wrapper.run_slice_test` (or the Bergomi
QMC/MC suites). Full dumps live in `results/metrics.json`.

| Model | Checkpoint | Benchmark | RMSE | MAE | Max \|err\| | Notes |
|-------|------------|-----------|------|-----|-------------|-------|
| 2D Black–Scholes | `two_d.pt` | BS closed form | **0.238** | 0.192 | 1.60 | ATM \(T=1\): 10.68 |
| HD Black–Scholes | `hd_minimal.pt` | BS closed form | **0.301** | 0.237 | 1.22 | ATM \(T=1\): 10.19 |
| Heston | `long_training_heston.pt` | COS method | **0.216** | 0.172 | 0.44 | Default test market |
| 1-factor Bergomi | `bergomi.pt` | QMC+ADD (131k) | **0.137** | 0.110 | 0.32 | Rel. RMSE 0.061; 0 negatives |
| 2-factor Bergomi | `bergomi2.pt` | MC (40k paths) | **0.278** | 0.229 | 0.52 | v1b feats; ATM $T=1$: 10.29 vs MC 10.11 |

1-factor Bergomi smile heatmaps (abs \(L^\infty\) vs QMC+ADD): baseline 0.30,
strong vol-of-vol 0.51, strong neg. skew 0.59, mild fast MR 0.21, slow MR 0.92,
near-BS 0.17 — see `results/bergomi/SUMMARY.md`.

Plots and reports: `results/<model>/`. Live SV demos write to `results/sv_demo/`.

## Stochastic volatility demos

Vanilla surface fits **and** an American down-and-out call (no closed form)
live side by side — see [`stochastic_volatility_demo/`](stochastic_volatility_demo/).
Outputs: [`results/sv_demo/`](results/sv_demo/).

```bash
python -m stochastic_volatility_demo.run_demo              # both
python -m stochastic_volatility_demo.run_vanilla_demo NVDA # smiles / tenors / 3D / Greeks
python -m stochastic_volatility_demo.run_barrier_demo NVDA # American DAO + Greeks
```

## Layout

```
├── pricing/              # PINN models + training loops
├── support_tools/        # load / test / MC / analytics
├── scripts/              # CLI train / test / plot entrypoints
├── checkpoints/          # active .pt weights (legacy/ for old ones)
├── results/              # PINN tests + sv_demo/ live market demos
├── notebooks/            # demos (+ archive/)
├── stochastic_volatility_demo/  # code for vanilla IV + American DAO demos
├── README.md
└── requirements.txt
```

| Path | Role |
|------|------|
| `pricing/two_d_option_pricing.py` | 2D BS, fixed \(r,\sigma\) |
| `pricing/hd_option_pricing.py` | HD BS, variable \(r,\sigma\) |
| `pricing/heston_option_pricing.py` | Heston BS-correction |
| `pricing/bergomi_option_pricing.py` | 1-factor Bergomi |
| `pricing/bergomi2_option_pricing.py` | 2-factor Bergomi |
| `support_tools/model_wrapper.py` | Universal load / price / test / Greeks |
| `results/bergomi2/SURFACE_COMPARISON.md` | IV-surface richness (prose) |

## Install

```bash
git clone <repo-url>
cd Physics-informed-Neural-Networks-for-Derivative-Pricing
pip install -r requirements.txt
```

Python 3.10+ and PyTorch 2.0+. Run commands from the repo root.

## Quick start

```python
from support_tools.model_wrapper import load_model, run_slice_test, predict_price

pinn, meta = load_model("checkpoints/two_d.pt")
print(meta["model_type"])  # two_d

results = run_slice_test(pinn, return_values=True, K=100, r=0.05, sigma=0.2)
print(predict_price(pinn, S=100, K=100, tau=1.0))
```

### Reproduce model tests

```bash
# 2D / HD / Heston via the wrapper (example)
python - <<'PY'
from support_tools.model_wrapper import load_model, run_slice_test
for ckpt in ["checkpoints/two_d.pt", "checkpoints/hd_minimal.pt",
             "checkpoints/long_training_heston.pt"]:
    pinn, meta = load_model(ckpt)
    run_slice_test(pinn, print_metrics=True)
PY

# 1-factor Bergomi extensive suite (slow)
python scripts/run_bergomi_extensive_tests.py --checkpoint checkpoints/bergomi.pt

# 2-factor Bergomi MC grid
python scripts/test_bergomi2.py --checkpoint checkpoints/bergomi2.pt
```

### Train

```python
import torch
from pricing.two_d_option_pricing import PINN, train_network

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pinn = PINN(x_min=-5, x_max=5, T=4.0, r=0.05, sigma=0.2, hidden=50, depth=5).to(device)
history = train_network(pinn, epochs=5000, best_model_path="checkpoints/my_model.pt")
```

```bash
python scripts/train_bergomi2.py --epochs 1200
```

Train **all** models locally (loss plots, slice metrics, comparison table under `artifacts/`):

```bash
python scripts/train_all_models.py --epochs 8000 --device cuda
```

2F Bergomi training defaults to **Sobol** collocation (`collocation_method="sobol"`); 2D / HD / Heston use Sobol ATM-biased collocation as well.

See `docs/REDUNDANCY_AUDIT.md` for duplicate scripts, legacy checkpoints, and unused benchmark helpers.

Walkthroughs: `notebooks/demo_all_models.ipynb`, `notebooks/demo_full.ipynb`.

## Checkpoints

| File | Status |
|------|--------|
| `checkpoints/two_d.pt` | Active |
| `checkpoints/hd_minimal.pt` | Active |
| `checkpoints/long_training_heston.pt` | Active |
| `checkpoints/bergomi.pt` | Active (softplus β=400) |
| `checkpoints/bergomi2.pt` | Active (softplus β=400) |
| `checkpoints/legacy/*` | Old feature sets / backups — do not use with current code |

## Notes

- Heston / Bergomi learn a correction \(U\) on a Black–Scholes baseline;
  positivity uses softplus \(\beta=400\) for Bergomi models.
- Heston ground truth: Fang–Oosterlee COS. Bergomi ground truth: MC / QMC+ADD.
- American constraints exist in BS modules but are off in the demos
  (`lambda_american=0`).

## License

Academic / thesis work. See repository for authorship details.
