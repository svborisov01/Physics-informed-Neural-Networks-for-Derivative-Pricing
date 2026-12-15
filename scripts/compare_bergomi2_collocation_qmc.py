#!/usr/bin/env python3
"""
Train 2-factor Bergomi PINNs with MC vs scrambled-Sobol collocation and compare
price errors against shared Bergomi-2 MC references.

Example
-------
python scripts/compare_bergomi2_collocation_qmc.py --epochs 1000 \\
  --out-dir results/bergomi2_collocation_qmc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pricing.bergomi2_option_pricing import PINN, _build_mc_anchor_batch, train_network
from support_tools.model_wrapper import predict_price
from support_tools.monte_carlo_pricing_tools import bergomi2_mc_grid


DOMAIN = dict(
    x_min=-3.0,
    x_max=3.0,
    X1_max=3.0,
    X2_max=3.0,
    T=2.0,
    r_max=0.15,
    xi0_max=0.12,
    omega_max=2.0,
    kappa_max=6.0,
    v_max=1.0,
    kappa_floor=0.25,
)


@dataclass(frozen=True)
class Market2F:
    name: str
    xi0: float = 0.04
    omega1: float = 1.0
    omega2: float = 0.6
    kappa1: float = 4.0
    kappa2: float = 0.8
    rho1: float = -0.6
    rho2: float = -0.3
    rho12: float = 0.2
    X1: float = 0.0
    X2: float = 0.0
    r: float = 0.05
    q: float = 0.0
    K: float = 100.0
    sigma_mode: str = "flat_fwd"
    stationary: bool = True

    def as_predict_kwargs(self) -> dict:
        return dict(
            X1=self.X1,
            X2=self.X2,
            r=self.r,
            xi0=self.xi0,
            omega1=self.omega1,
            omega2=self.omega2,
            kappa1=self.kappa1,
            kappa2=self.kappa2,
            rho1=self.rho1,
            rho2=self.rho2,
            rho12=self.rho12,
            sigma_mode=self.sigma_mode,
            stationary=self.stationary,
        )


DEFAULT_MARKETS = (
    Market2F("baseline"),
    Market2F("strong_vovol", omega1=1.8, omega2=1.0),
    Market2F("strong_neg_skew", rho1=-0.85, rho2=-0.5),
    Market2F("near_bs", omega1=0.05, omega2=0.05, rho1=0.0, rho2=0.0, rho12=0.0),
)


def error_norms(err: np.ndarray) -> dict:
    abs_e = np.abs(np.asarray(err, dtype=np.float64).ravel())
    return {
        "MAE": float(abs_e.mean()),
        "RMSE": float(np.sqrt(np.mean(abs_e**2))),
        "Linf": float(abs_e.max()) if abs_e.size else 0.0,
    }


def make_pinn(seed: int, hidden: int, depth: int, feature_set: str, device) -> PINN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return PINN(
        **DOMAIN,
        call_put="Call",
        hidden=hidden,
        depth=depth,
        feature_set=feature_set,
    ).to(device)


def pinn_price_grid(pinn, S_grid, tau_grid, market: Market2F) -> np.ndarray:
    out = np.empty((len(S_grid), len(tau_grid)), dtype=np.float64)
    kw = market.as_predict_kwargs()
    for i, S in enumerate(S_grid):
        for j, tau in enumerate(tau_grid):
            p = predict_price(pinn, S=float(S), K=market.K, tau=float(tau), **kw)
            out[i, j] = float(p.detach().cpu().reshape(-1)[0])
    return out


def build_refs(
    markets: list[Market2F],
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict:
    refs = {}
    for m in markets:
        print(f"  MC reference: {m.name} …", flush=True)
        mc, se = bergomi2_mc_grid(
            S_grid=S_grid,
            tau_grid=tau_grid,
            K=m.K,
            r=m.r,
            q=m.q,
            xi0=m.xi0,
            omega1=m.omega1,
            omega2=m.omega2,
            kappa1=m.kappa1,
            kappa2=m.kappa2,
            rho1=m.rho1,
            rho2=m.rho2,
            rho12=m.rho12,
            X1_0=m.X1,
            X2_0=m.X2,
            call_put="Call",
            n_paths=n_paths,
            n_steps=n_steps,
            stationary=m.stationary,
            seed=seed,
        )
        refs[m.name] = {"mc": mc, "stderr": se, "market": m}
    return refs


def evaluate_against_refs(pinn, markets, refs, S_grid, tau_grid) -> dict:
    out = {}
    for m in markets:
        mc = refs[m.name]["mc"]
        pinn_p = pinn_price_grid(pinn, S_grid, tau_grid, m)
        abs_err = np.abs(pinn_p - mc)
        rel_err = abs_err / (np.abs(mc) + 1.0)
        out[m.name] = {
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


def plot_loss_curves(histories: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, hist in histories.items():
        ax.semilogy(hist["epoch"], hist["total"], label=name, linewidth=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("total loss")
    ax.set_title("Bergomi 2F training loss: MC vs Sobol collocation")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_error_bars(summary: dict, path: Path) -> None:
    methods = list(summary["methods"].keys())
    markets = list(next(iter(summary["methods"].values()))["metrics"].keys())
    x = np.arange(len(markets))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in zip(
        axes,
        ("RMSE", "Linf"),
        ("Absolute RMSE vs MC", "Absolute L∞ vs MC"),
    ):
        for i, method in enumerate(methods):
            vals = [
                summary["methods"][method]["metrics"][s]["abs_norms"][key]
                for s in markets
            ]
            ax.bar(x + (i - 0.5) * width, vals, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(markets, rotation=25, ha="right")
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_markdown(summary: dict, path: Path) -> None:
    methods = list(summary["methods"].keys())
    markets = list(next(iter(summary["methods"].values()))["metrics"].keys())
    lines = [
        "# Bergomi 2F collocation: MC vs scrambled Sobol",
        "",
        f"- epochs: `{summary['config']['epochs']}`",
        f"- N_pde / N_boundary: `{summary['config']['N_pde']}` / `{summary['config']['N_boundary']}`",
        f"- architecture: depth `{summary['config']['depth']}`, width `{summary['config']['hidden']}`, "
        f"feature_set `{summary['config']['feature_set']}`",
        f"- eval paths (MC): `{summary['config']['n_paths']}`",
        f"- shared MC anchor: `{summary['config']['use_mc_anchor']}` "
        f"(paths=`{summary['config']['mc_anchor_paths']}`)",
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
        "## Price error vs MC (absolute)",
        "",
        "| market | method | RMSE | MAE | L∞ | rel RMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in markets:
        for m in methods:
            met = summary["methods"][m]["metrics"][s]
            a, r = met["abs_norms"], met["rel_norms"]
            lines.append(
                f"| {s} | `{m}` | {a['RMSE']:.6f} | {a['MAE']:.6f} | "
                f"{a['Linf']:.6f} | {r['RMSE']:.6f} |"
            )
    lines += ["", "## Aggregate (mean over markets)", ""]
    for m in methods:
        rmses = [
            summary["methods"][m]["metrics"][s]["abs_norms"]["RMSE"] for s in markets
        ]
        rels = [
            summary["methods"][m]["metrics"][s]["rel_norms"]["RMSE"] for s in markets
        ]
        lines.append(
            f"- `{m}`: mean abs RMSE = **{float(np.mean(rmses)):.6f}**, "
            f"mean rel RMSE = **{float(np.mean(rels)):.6f}**"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--n-pde", type=int, default=3500)
    p.add_argument("--n-boundary", type=int, default=1200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--feature-set", default="v1b", choices=["v1", "v1b", "v2"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-paths", type=int, default=40_000)
    p.add_argument("--n-steps", type=int, default=80)
    p.add_argument("--mc-anchor-paths", type=int, default=20_000)
    p.add_argument("--print-every", type=int, default=100)
    p.add_argument("--no-mc-anchor", action="store_true")
    p.add_argument(
        "--markets",
        type=str,
        default="baseline,strong_vovol,strong_neg_skew,near_bs",
    )
    p.add_argument("--methods", type=str, default="mc,sobol")
    p.add_argument("--out-dir", type=str, default="results/bergomi2_collocation_qmc")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    market_map = {m.name: m for m in DEFAULT_MARKETS}
    markets = [market_map[n.strip()] for n in args.markets.split(",") if n.strip()]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    S_grid = np.arange(80.0, 130.0 + 0.5, 10.0, dtype=np.float64)
    tau_grid = np.linspace(0.25, 1.5, 6, dtype=np.float64)

    print("Building shared MC references…", flush=True)
    t_ref = time.time()
    refs = build_refs(
        markets,
        S_grid,
        tau_grid,
        n_paths=args.n_paths,
        n_steps=args.n_steps,
        seed=args.seed + 99,
    )
    print(f"References ready in {time.time() - t_ref:.1f}s", flush=True)

    use_anchor = not args.no_mc_anchor
    anchor = None
    if use_anchor:
        print(
            f"Building shared MC anchor (n_paths={args.mc_anchor_paths})…",
            flush=True,
        )
        t0 = time.time()
        anchor = _build_mc_anchor_batch(
            device,
            torch.float32,
            n_paths=args.mc_anchor_paths,
            n_steps=64,
            seed=7,
        )
        print(
            f"Anchor ready in {time.time() - t0:.1f}s "
            f"({int(anchor['u_mc'].shape[0])} pts)",
            flush=True,
        )

    np.savez_compressed(
        out_dir / "mc_refs.npz",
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
            "feature_set": args.feature_set,
            "seed": args.seed,
            "n_paths": args.n_paths,
            "n_steps": args.n_steps,
            "use_mc_anchor": use_anchor,
            "mc_anchor_paths": args.mc_anchor_paths if use_anchor else 0,
            "markets": [m.name for m in markets],
            "device": str(device),
            "domain": DOMAIN,
        },
        "methods": {},
    }

    for method in methods:
        print(f"\n=== Training collocation_method={method!r} ===", flush=True)
        pinn = make_pinn(
            args.seed, args.hidden, args.depth, args.feature_set, device
        )
        ckpt_path = ckpt_dir / f"bergomi2_col_{method}.pt"
        t0 = time.time()
        hist = train_network(
            pinn,
            N_pde=args.n_pde,
            N_boundary=args.n_boundary,
            epochs=args.epochs,
            lr=args.lr,
            sigma_mode="flat_fwd",
            stationary=True,
            detach_source=False,
            relative_bs=True,
            balance_losses=False,
            use_mc_anchor=use_anchor,
            mc_anchor_batch=anchor,
            lambda_data=2.0 if use_anchor else 0.0,
            print_every=args.print_every,
            best_model_path=str(ckpt_path),
            save_model=True,
            collocation_method=method,
        )
        wall = time.time() - t0
        histories[method] = hist
        print(f"Evaluating {method}…", flush=True)
        metrics_raw = evaluate_against_refs(pinn, markets, refs, S_grid, tau_grid)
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
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nWrote results under {out_dir}", flush=True)
    print((out_dir / "SUMMARY.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
