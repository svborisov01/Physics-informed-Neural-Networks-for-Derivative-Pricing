#!/usr/bin/env python3
"""
Train all PINN pricers with a unified CLI and write artifacts for local long runs.

Outputs (under ``--out-dir``, default ``artifacts/full_training_run``):

  - ``config.json`` — run configuration
  - ``<model>/config.json``, ``training_history.json``, ``checkpoint.pt``
  - ``<model>/loss_convergence.png``
  - ``<model>/slice_eval.json`` — RMSE / MAE / L∞ vs analytical or MC benchmark
  - ``<model>/error_heatmap.png`` — |PINN − benchmark| on the eval grid
  - ``comparison_table.md`` / ``comparison_table.json`` — aggregate metrics

Example (short smoke test):

  python scripts/train_all_models.py --epochs 50 --models two_d,heston --smoke-eval

Full local run:

  python scripts/train_all_models.py --epochs 8000 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pricing.bergomi2_option_pricing import PINN as PINN_Bergomi2
from pricing.bergomi2_option_pricing import _build_mc_anchor_batch, train_network as train_bergomi2
from pricing.bergomi_option_pricing import PINN as PINN_Bergomi1
from pricing.bergomi_option_pricing import train_network as train_bergomi1
from pricing.hd_option_pricing import PINN as PINN_HD
from pricing.hd_option_pricing import train_network as train_hd
from pricing.heston_option_pricing import PINN as PINN_Heston
from pricing.heston_option_pricing import train_network as train_heston
from pricing.two_d_option_pricing import PINN as PINN_2D
from pricing.two_d_option_pricing import train_network as train_2d
from support_tools.grid_based_pricing_tools import heston_fd_european
from support_tools.model_wrapper import get_default_test_params, run_slice_test


@dataclass
class ModelSpec:
    key: str
    label: str
    benchmark: str
    build: Callable[[torch.device], torch.nn.Module]
    train: Callable[..., dict]
    train_kwargs: Dict[str, Any]
    eval_overrides: Dict[str, Any]


def _json_safe(obj: Any) -> Any:
    """Recursively convert a structure to JSON-serializable data (incl. torch tensors)."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return {
            "_type": "torch.Tensor",
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if isinstance(obj, dict):
        if "u_mc" in obj and isinstance(obj.get("u_mc"), torch.Tensor):
            return {
                "_type": "mc_anchor_batch",
                "n_points": int(obj["u_mc"].shape[0]),
                "keys": sorted(k for k in obj.keys()),
            }
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if callable(obj):
        return repr(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _json_default(obj):
    """``json.dumps`` fallback for leaf values (prefer ``_json_safe`` on the root)."""
    return _json_safe(obj)


def _plot_loss(history: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    keys = [k for k in ("total", "physics", "terminal", "boundary", "data", "american") if k in history]
    for k in keys:
        if history[k]:
            ax.semilogy(history["epoch"], history[k], label=k, alpha=0.85)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _error_heatmap(
    spot_grid: np.ndarray,
    tau_grid: np.ndarray,
    err: np.ndarray,
    path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(
        err.T,
        aspect="auto",
        origin="lower",
        extent=[spot_grid.min(), spot_grid.max(), tau_grid.min(), tau_grid.max()],
        cmap="magma",
    )
    ax.set_xlabel("spot S")
    ax.set_ylabel("τ (years)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="|error|")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _slice_metrics(pinn, overrides: dict, smoke: bool) -> dict:
    params = {**get_default_test_params(pinn), **overrides}
    if smoke:
        params.update(n_tau=6, s_step=max(params.get("s_step", 5) * 2, 10))
    spot, tau, mse, pinn_p, bench_p = run_slice_test(
        pinn, return_values=True, print_metrics=False, **params
    )
    err = np.abs(pinn_p - bench_p)
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(err)),
        "Linf": float(np.max(err)),
        "benchmark": params,
        "grids": {
            "spot": spot.tolist(),
            "tau": tau.tolist(),
        },
        "pinn": pinn_p,
        "bench": bench_p,
        "err": err,
        "spot": spot,
        "tau": tau,
    }


def _heston_fd_point(
    S: float,
    K: float,
    tau: float,
    r: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    v0: float,
    fd_grid: tuple[int, int, int],
) -> float:
    n_s, n_v, n_t = fd_grid
    _, s_grid, v_grid, u_all = heston_fd_european(
        option_type="call",
        S_max=max(S * 3, 200.0),
        v_max=max(theta * 3, 1.0),
        T=float(tau),
        K=K,
        r=r,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
        N_S=n_s,
        N_v=n_v,
        N_t=n_t,
    )
    i = int(np.argmin(np.abs(s_grid - S)))
    j = int(np.argmin(np.abs(v_grid - v0)))
    return float(u_all[0, j, i])


def _heston_fd_table(pinn, smoke: bool) -> dict:
    """PINN vs COS (slice) + sparse FD spot checks at ATM."""
    base = get_default_test_params(pinn)
    K = float(base["K"])
    market = dict(
        r=0.05,
        v=0.04,
        kappa=2.0,
        theta=0.04,
        sigma=0.3,
        rho=-0.7,
    )
    taus = [0.5, 1.0, 1.5] if not smoke else [1.0]
    fd_grid = (80, 25, 40) if smoke else (120, 40, 80)
    rows = []
    for tau in taus:
        from support_tools.model_wrapper import predict_price

        p = float(
            predict_price(
                pinn,
                S=K,
                K=K,
                tau=tau,
                **{k: market[k] for k in ("r", "v", "kappa", "theta", "sigma", "rho")},
            )
            .detach()
            .cpu()
            .reshape(-1)[0]
        )
        from support_tools.analytical_pricing_tools import heston_call_price

        cos = float(
            heston_call_price(
                K,
                K,
                tau,
                market["r"],
                0.0,
                market["v"],
                market["kappa"],
                market["theta"],
                market["sigma"],
                market["rho"],
            )[0]
        )
        try:
            fd = _heston_fd_point(
                K, K, tau, market["r"], market["kappa"], market["theta"],
                market["sigma"], market["rho"], market["v"], fd_grid,
            )
        except Exception as exc:  # pragma: no cover
            fd = float("nan")
            fd_note = str(exc)
        else:
            fd_note = None
        rows.append(
            dict(
                tau=tau,
                pinn_atm=p,
                cos_atm=cos,
                fd_atm=fd,
                err_vs_cos=abs(p - cos),
                err_vs_fd=abs(p - fd) if np.isfinite(fd) else None,
                fd_note=fd_note,
            )
        )
    return {"heston_fd_spot_checks": rows, "fd_grid": fd_grid}


def _model_specs(
    epochs: int,
    n_pde: int,
    n_boundary: int,
    seed: int,
    mc_paths_bergomi: int,
    mc_paths_bergomi2: int,
    device: torch.device,
) -> Dict[str, ModelSpec]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    anchor = _build_mc_anchor_batch(device, torch.float32, n_paths=20_000, n_steps=64, seed=7)

    return {
        "two_d": ModelSpec(
            key="two_d",
            label="2D Black–Scholes",
            benchmark="BS closed form",
            build=lambda dev: PINN_2D(
                x_min=-5.0,
                x_max=5.0,
                T=4.0,
                r=0.05,
                sigma=0.2,
                hidden=128,
                depth=4,
            ).to(dev),
            train=train_2d,
            train_kwargs=dict(
                n_pde=n_pde,
                n_boundary=n_boundary,
                epochs=epochs,
                lr=1e-4,
                collocation_method="mc",
                print_every=max(epochs // 20, 50),
                save_model=True,
            ),
            eval_overrides={},
        ),
        "hd": ModelSpec(
            key="hd",
            label="HD Black–Scholes",
            benchmark="BS closed form",
            build=lambda dev: PINN_HD(
                x_min=-3.0,
                x_max=3.0,
                T=4.0,
                r_max=0.3,
                sigma_max=0.5,
                hidden=128,
                depth=4,
            ).to(dev),
            train=train_hd,
            train_kwargs=dict(
                n_pde=n_pde,
                n_boundary=n_boundary,
                epochs=epochs,
                lr=1e-4,
                collocation_method="sobol",
                print_every=max(epochs // 20, 50),
                save_model=True,
            ),
            eval_overrides={},
        ),
        "heston": ModelSpec(
            key="heston",
            label="Heston",
            benchmark="COS (+ FD spot checks)",
            build=lambda dev: PINN_Heston(
                x_min=np.log(0.01),
                x_max=np.log(15.0),
                v_max=0.5,
                T=4.0,
                r_max=0.2,
                kappa_max=5.0,
                theta_max=0.5,
                sigma_max=0.5,
                hidden=128,
                depth=4,
            ).to(dev),
            train=train_heston,
            train_kwargs=dict(
                N_pde=n_pde,
                N_boundary=n_boundary,
                epochs=epochs,
                lr=1e-4,
                sigma_mode="hybrid",
                collocation_method="sobol",
                print_every=max(epochs // 20, 50),
                save_model=True,
            ),
            eval_overrides={},
        ),
        "bergomi1": ModelSpec(
            key="bergomi1",
            label="Bergomi 1F",
            benchmark="QMC+ADD",
            build=lambda dev: PINN_Bergomi1(
                x_min=-1.5,
                x_max=1.5,
                X_max=3.0,
                T=2.0,
                r_max=0.1,
                xi0_max=0.15,
                omega_max=2.0,
                kappa_max=5.0,
                hidden=128,
                depth=4,
            ).to(dev),
            train=train_bergomi1,
            train_kwargs=dict(
                N_pde=n_pde,
                N_boundary=n_boundary,
                epochs=epochs,
                lr=1e-4,
                collocation_method="mc",
                print_every=max(epochs // 20, 50),
                save_model=True,
            ),
            eval_overrides=dict(n_mc_paths=mc_paths_bergomi, n_mc_steps=96),
        ),
        "bergomi2": ModelSpec(
            key="bergomi2",
            label="Bergomi 2F",
            benchmark="MC",
            build=lambda dev: PINN_Bergomi2(
                x_min=-3.0,
                x_max=3.0,
                X1_max=3.0,
                X2_max=3.0,
                T=2.0,
                r_max=0.15,
                xi0_max=0.12,
                omega_max=2.0,
                kappa_max=6.0,
                hidden=96,
                depth=4,
                feature_set="v1b",
            ).to(dev),
            train=train_bergomi2,
            train_kwargs=dict(
                N_pde=n_pde,
                N_boundary=n_boundary,
                epochs=epochs,
                lr=1e-4,
                sigma_mode="flat_fwd",
                use_mc_anchor=True,
                mc_anchor_batch=anchor,
                lambda_data=2.0,
                collocation_method="sobol",
                print_every=max(epochs // 20, 50),
                save_model=True,
            ),
            eval_overrides=dict(n_mc_paths=mc_paths_bergomi2, n_mc_steps=80),
        ),
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="artifacts/full_training_run")
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--n-pde", type=int, default=5000)
    p.add_argument("--n-boundary", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cpu | cuda | cuda:0 …")
    p.add_argument(
        "--models",
        default="two_d,hd,heston,bergomi1,bergomi2",
        help="Comma-separated subset",
    )
    p.add_argument("--mc-paths-bergomi", type=int, default=131_072)
    p.add_argument("--mc-paths-bergomi2", type=int, default=40_000)
    p.add_argument(
        "--smoke-eval",
        action="store_true",
        help="Coarser eval grids (faster; for debugging)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    specs = _model_specs(
        args.epochs,
        args.n_pde,
        args.n_boundary,
        args.seed,
        args.mc_paths_bergomi,
        args.mc_paths_bergomi2,
        device,
    )

    run_config = {
        "epochs": args.epochs,
        "n_pde": args.n_pde,
        "n_boundary": args.n_boundary,
        "seed": args.seed,
        "device": str(device),
        "models": model_keys,
        "smoke_eval": args.smoke_eval,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    table_rows: List[dict] = []

    for key in model_keys:
        if key not in specs:
            raise SystemExit(f"Unknown model key: {key}")
        spec = specs[key]
        model_dir = out_dir / key
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt = model_dir / "checkpoint.pt"
        (model_dir / "config.json").write_text(
            json.dumps(
                _json_safe(
                    {
                        "key": spec.key,
                        "label": spec.label,
                        "benchmark": spec.benchmark,
                        "train_kwargs": spec.train_kwargs,
                        "eval_overrides": spec.eval_overrides,
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"\n========== Training {spec.label} ({key}) ==========", flush=True)
        pinn = spec.build(device)
        t0 = time.time()
        history = spec.train(
            pinn,
            best_model_path=str(ckpt),
            **spec.train_kwargs,
        )
        wall = time.time() - t0
        hist_path = model_dir / "training_history.json"
        hist_serializable = {
            k: v
            for k, v in history.items()
            if isinstance(v, (list, float, int, str, bool)) or v is None
        }
        hist_serializable["wall_s"] = wall
        hist_path.write_text(
            json.dumps(hist_serializable, indent=2), encoding="utf-8"
        )
        _plot_loss(
            history,
            model_dir / "loss_convergence.png",
            f"{spec.label} — training loss",
        )

        print(f"Evaluating {spec.label}…", flush=True)
        pinn.eval()
        metrics = _slice_metrics(pinn, spec.eval_overrides, args.smoke_eval)
        extra = {}
        if key == "heston":
            extra = _heston_fd_table(pinn, args.smoke_eval)
        eval_out = {
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "Linf": metrics["Linf"],
            "benchmark": spec.benchmark,
            "wall_train_s": wall,
            "best_loss": hist_serializable.get("best_loss"),
            "best_epoch": hist_serializable.get("best_epoch"),
            **extra,
        }
        (model_dir / "slice_eval.json").write_text(
            json.dumps(eval_out, indent=2, default=_json_default), encoding="utf-8"
        )
        np.savez_compressed(
            model_dir / "slice_eval.npz",
            spot=metrics["spot"],
            tau=metrics["tau"],
            pinn=metrics["pinn"],
            bench=metrics["bench"],
            err=metrics["err"],
        )
        _error_heatmap(
            metrics["spot"],
            metrics["tau"],
            metrics["err"],
            model_dir / "error_heatmap.png",
            f"{spec.label}: |PINN − {spec.benchmark}|",
        )
        table_rows.append(
            {
                "model": key,
                "label": spec.label,
                "benchmark": spec.benchmark,
                **{k: eval_out[k] for k in ("RMSE", "MAE", "Linf", "best_epoch")},
            }
        )
        print(
            f"  {key}: RMSE={metrics['RMSE']:.6f} "
            f"MAE={metrics['MAE']:.6f} Linf={metrics['Linf']:.6f}",
            flush=True,
        )

    table_path = out_dir / "comparison_table.json"
    table_path.write_text(
        json.dumps(table_rows, indent=2), encoding="utf-8"
    )
    md_lines = [
        "# PINN training comparison",
        "",
        f"Epochs: `{args.epochs}` | Device: `{device}` | Output: `{out_dir}`",
        "",
        "| Model | Benchmark | RMSE | MAE | L∞ | best epoch |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        md_lines.append(
            f"| {row['label']} | {row['benchmark']} | "
            f"{row['RMSE']:.6f} | {row['MAE']:.6f} | {row['Linf']:.6f} | "
            f"{row.get('best_epoch', '—')} |"
        )
    (out_dir / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nArtifacts written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()