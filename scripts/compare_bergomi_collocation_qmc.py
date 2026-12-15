#!/usr/bin/env python3
"""
Train 1-factor Bergomi PINNs with MC vs scrambled-Sobol collocation and compare
price errors against Bergomi QMC+ADD references.

Example
-------
python scripts/compare_bergomi_collocation_qmc.py --epochs 1200 --out-dir results/bergomi_collocation_qmc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pricing.bergomi_option_pricing import PINN, train_network
from support_tools.bergomi_test_suite import (
    DEFAULT_SMILE_SETS,
    SmileParams,
    error_norms,
    pinn_price_grid,
)
from support_tools.monte_carlo_pricing_tools import bergomi_qmc_add_grid


DOMAIN = dict(
    x_min=-1.5,
    x_max=1.5,
    X_max=3.0,
    T=2.0,
    r_max=0.1,
    xi0_max=0.15,
    omega_max=2.0,
    kappa_max=5.0,
    v_max=1.0,
    kappa_floor=0.25,
)


def make_pinn(seed: int, hidden: int, depth: int, device: torch.device) -> PINN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    pinn = PINN(
        **DOMAIN,
        call_put="Call",
        hidden=hidden,
        depth=depth,
    )
    return pinn.to(device)


def evaluate_against_refs(
    pinn,
    smiles: list[SmileParams],
    refs: dict[str, dict],
) -> dict:
    out = {}
    for smile in smiles:
        ref = refs[smile.name]
        pinn_p = pinn_price_grid(pinn, ref["S_grid"], ref["tau_grid"], ref["K"], smile)
        abs_err = np.abs(pinn_p - ref["mc"])
        rel_err = abs_err / (np.abs(ref["mc"]) + 1.0)
        out[smile.name] = {
            "abs_norms": error_norms(abs_err),
            "rel_norms": error_norms(rel_err),
            "positivity": {
                "n_negative": int((pinn_p < 0).sum()),
                "min_price": float(np.min(pinn_p)),
            },
            "pinn": pinn_p,
            "abs_err": abs_err,
            "rel_err": rel_err,
        }
    return out


def build_refs(
    smiles: list[SmileParams],
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    K: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict[str, dict]:
    refs = {}
    for smile in smiles:
        print(f"  QMC+ADD reference: {smile.name} …", flush=True)
        mc, se = bergomi_qmc_add_grid(
            S_grid=S_grid,
            tau_grid=tau_grid,
            K=K,
            r=smile.r,
            q=smile.q,
            xi0=smile.xi0,
            omega=smile.omega,
            kappa=smile.kappa,
            rho=smile.rho,
            X0=smile.X,
            call_put="Call",
            n_paths=n_paths,
            n_steps=n_steps,
            stationary=smile.stationary,
            seed=seed,
        )
        refs[smile.name] = {
            "S_grid": S_grid,
            "tau_grid": tau_grid,
            "K": K,
            "mc": mc,
            "stderr": se,
            "smile": smile,
        }
    return refs


def plot_loss_curves(histories: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, hist in histories.items():
        ax.semilogy(hist["epoch"], hist["total"], label=name, linewidth=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("total loss")
    ax.set_title("Bergomi 1F training loss: MC vs Sobol collocation")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_error_bars(summary: dict, path: Path) -> None:
    methods = list(summary["methods"].keys())
    smiles = list(next(iter(summary["methods"].values()))["metrics"].keys())
    x = np.arange(len(smiles))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in zip(
        axes,
        ("RMSE", "Linf"),
        ("Absolute RMSE vs QMC+ADD", "Absolute L∞ vs QMC+ADD"),
    ):
        for i, method in enumerate(methods):
            vals = [
                summary["methods"][method]["metrics"][s]["abs_norms"][key]
                for s in smiles
            ]
            ax.bar(x + (i - 0.5) * width, vals, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(smiles, rotation=25, ha="right")
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_markdown(summary: dict, path: Path) -> None:
    methods = list(summary["methods"].keys())
    smiles = list(next(iter(summary["methods"].values()))["metrics"].keys())
    lines = [
        "# Bergomi 1F collocation: MC vs scrambled Sobol",
        "",
        f"- epochs: `{summary['config']['epochs']}`",
        f"- N_pde / N_boundary: `{summary['config']['N_pde']}` / `{summary['config']['N_boundary']}`",
        f"- architecture: depth `{summary['config']['depth']}`, width `{summary['config']['hidden']}`",
        f"- eval paths (QMC+ADD): `{summary['config']['n_paths']}`",
        "",
        "## Training",
        "",
        "| method | best loss | best epoch | wall time (s) |",
        "|---|---:|---:|---:|",
    ]
    for m in methods:
        tr = summary["methods"][m]["train"]
        lines.append(
            f"| `{m}` | {tr['best_loss']:.6e} | {tr['best_epoch']} | {tr['wall_s']:.1f} |"
        )
    lines += [
        "",
        "## Price error vs QMC+ADD (absolute)",
        "",
        "| smile | method | RMSE | MAE | L∞ | rel RMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in smiles:
        for m in methods:
            met = summary["methods"][m]["metrics"][s]
            a, r = met["abs_norms"], met["rel_norms"]
            lines.append(
                f"| {s} | `{m}` | {a['RMSE']:.6f} | {a['MAE']:.6f} | "
                f"{a['Linf']:.6f} | {r['RMSE']:.6f} |"
            )
    # Aggregate mean RMSE
    lines += ["", "## Aggregate (mean over smiles)", ""]
    for m in methods:
        rmses = [
            summary["methods"][m]["metrics"][s]["abs_norms"]["RMSE"] for s in smiles
        ]
        rels = [
            summary["methods"][m]["metrics"][s]["rel_norms"]["RMSE"] for s in smiles
        ]
        lines.append(
            f"- `{m}`: mean abs RMSE = **{float(np.mean(rmses)):.6f}**, "
            f"mean rel RMSE = **{float(np.mean(rels)):.6f}**"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=1200)
    p.add_argument("--n-pde", type=int, default=4000)
    p.add_argument("--n-boundary", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-paths", type=int, default=65536)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--print-every", type=int, default=100)
    p.add_argument(
        "--smiles",
        type=str,
        default="baseline,strong_vovol,strong_neg_skew,near_bs",
        help="Comma-separated SmileParams names from DEFAULT_SMILE_SETS",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="results/bergomi_collocation_qmc",
    )
    p.add_argument(
        "--methods",
        type=str,
        default="mc,sobol",
        help="Comma-separated collocation methods to train",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    smile_map = {s.name: s for s in DEFAULT_SMILE_SETS}
    smiles = [smile_map[n.strip()] for n in args.smiles.split(",") if n.strip()]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    S_grid = np.arange(70.0, 140.0 + 1e-12, 5.0, dtype=np.float64)
    tau_grid = np.linspace(0.25, 1.5, 11, dtype=np.float64)
    K = 100.0

    print("Building shared QMC+ADD references…", flush=True)
    t_ref = time.time()
    refs = build_refs(
        smiles,
        S_grid,
        tau_grid,
        K,
        n_paths=args.n_paths,
        n_steps=args.n_steps,
        seed=args.seed + 99,
    )
    print(f"References ready in {time.time() - t_ref:.1f}s", flush=True)
    np.savez_compressed(
        out_dir / "qmc_refs.npz",
        S_grid=S_grid,
        tau_grid=tau_grid,
        **{f"mc_{k}": v["mc"] for k, v in refs.items()},
        **{f"se_{k}": v["stderr"] for k, v in refs.items()},
    )

    histories = {}
    summary = {
        "config": {
            "epochs": args.epochs,
            "N_pde": args.n_pde,
            "N_boundary": args.n_boundary,
            "lr": args.lr,
            "hidden": args.hidden,
            "depth": args.depth,
            "seed": args.seed,
            "n_paths": args.n_paths,
            "n_steps": args.n_steps,
            "smiles": [s.name for s in smiles],
            "device": str(device),
            "domain": DOMAIN,
        },
        "methods": {},
    }

    for method in methods:
        print(f"\n=== Training collocation_method={method!r} ===", flush=True)
        pinn = make_pinn(args.seed, args.hidden, args.depth, device)
        ckpt_path = ckpt_dir / f"bergomi_col_{method}.pt"
        t0 = time.time()
        hist = train_network(
            pinn,
            N_pde=args.n_pde,
            N_boundary=args.n_boundary,
            epochs=args.epochs,
            lr=args.lr,
            print_every=args.print_every,
            best_model_path=str(ckpt_path),
            save_model=True,
            collocation_method=method,
        )
        wall = time.time() - t0
        histories[method] = hist
        print(f"Evaluating {method}…", flush=True)
        metrics_raw = evaluate_against_refs(pinn, smiles, refs)
        metrics = {
            name: {
                "abs_norms": m["abs_norms"],
                "rel_norms": m["rel_norms"],
                "positivity": m["positivity"],
            }
            for name, m in metrics_raw.items()
        }
        summary["methods"][method] = {
            "train": {
                "best_loss": float(hist["best_loss"]),
                "best_epoch": int(hist["best_epoch"]),
                "wall_s": float(wall),
                "checkpoint": str(ckpt_path),
            },
            "metrics": metrics,
        }
        # Persist per-method error grids
        np.savez_compressed(
            out_dir / f"errors_{method}.npz",
            **{f"abs_{n}": metrics_raw[n]["abs_err"] for n in metrics_raw},
            **{f"rel_{n}": metrics_raw[n]["rel_err"] for n in metrics_raw},
            **{f"pinn_{n}": metrics_raw[n]["pinn"] for n in metrics_raw},
        )

    plot_loss_curves(histories, out_dir / "loss_curves.png")
    plot_error_bars(summary, out_dir / "error_bars.png")
    write_markdown(summary, out_dir / "SUMMARY.md")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nWrote results under {out_dir}", flush=True)
    print((out_dir / "SUMMARY.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
