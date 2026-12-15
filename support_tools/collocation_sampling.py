"""
Collocation point sampling for BS / Heston PINNs (MC and scrambled Sobol').
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from support_tools.collocation_qmc import affine_from_unit, sobol_standard_normal, sobol_uniform


def _use_qmc(method: str) -> bool:
    return str(method).lower() in {"sobol", "qmc", "qmc_sobol"}


def sample_x_tau(
    x_min: float,
    x_max: float,
    T: float,
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
    atm_fraction: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample (x, tau) with optional ATM bias on log-moneyness."""
    N = int(N)
    n_atm = max(1, int(N * float(atm_fraction)))
    n_unif = N - n_atm

    if _use_qmc(method):
        u = sobol_uniform(N, 3, seed=seed, device=device, dtype=dtype)
        z = sobol_standard_normal(
            N,
            1,
            seed=None if seed is None else int(seed) + 11,
            device=device,
            dtype=dtype,
        )
        x_unif = affine_from_unit(u[:n_unif, 0:1], x_min, x_max)
        x_atm = (0.15 * z[:n_atm, 0:1]).clamp(x_min, x_max)
        x = torch.cat([x_unif, x_atm], dim=0)
        tau_u = affine_from_unit(u[:, 1:2], 1e-4, float(T))
        perm = torch.argsort(u[:, 2])
        x = x[perm].detach().requires_grad_(True)
        tau = tau_u[perm].requires_grad_(True)
    else:
        x_unif = x_min + (x_max - x_min) * torch.rand(
            n_unif, 1, device=device, dtype=dtype
        )
        x_atm = (0.15 * torch.randn(n_atm, 1, device=device, dtype=dtype)).clamp(
            x_min, x_max
        )
        x = torch.cat([x_unif, x_atm], dim=0)
        tau = 1e-4 + (float(T) - 1e-4) * torch.rand(N, 1, device=device, dtype=dtype)
        perm = torch.randperm(N, device=device)
        x = x[perm].detach().requires_grad_(True)
        tau = tau[perm].requires_grad_(True)

    return x, tau


def sample_x_only(
    x_min: float,
    x_max: float,
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
    atm_fraction: float = 0.5,
    T: float = 1.0,
) -> torch.Tensor:
    x, _ = sample_x_tau(
        x_min,
        x_max,
        T=float(T),
        N=N,
        device=device,
        dtype=dtype,
        method=method,
        seed=seed,
        atm_fraction=atm_fraction,
    )
    return x


def sample_tau_only(
    T: float,
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
) -> torch.Tensor:
    if _use_qmc(method):
        u = sobol_uniform(N, 1, seed=seed, device=device, dtype=dtype)
        return affine_from_unit(u, 1e-4, float(T)).requires_grad_(True)
    return (
        1e-4 + (float(T) - 1e-4) * torch.rand(N, 1, device=device, dtype=dtype)
    ).requires_grad_(True)


def sample_uniform_box(
    lows: Sequence[float],
    highs: Sequence[float],
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Independent uniforms on hyper-rectangle, shape ``(N, d)``."""
    d = len(lows)
    if _use_qmc(method):
        u = sobol_uniform(N, d, seed=seed, device=device, dtype=dtype)
        cols = [
            affine_from_unit(u[:, j : j + 1], lows[j], highs[j]) for j in range(d)
        ]
        return torch.cat(cols, dim=1)
    out = torch.empty(N, d, device=device, dtype=dtype)
    for j, (lo, hi) in enumerate(zip(lows, highs)):
        out[:, j : j + 1] = lo + (hi - lo) * torch.rand(N, 1, device=device, dtype=dtype)
    return out


def sample_hd_collocation(
    x_min: float,
    x_max: float,
    T: float,
    r_max: float,
    sigma_max: float,
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, tau, r, sigma) for variable-parameter BS PINNs."""
    x, tau = sample_x_tau(
        x_min, x_max, T, N, device, dtype, method=method, seed=seed
    )
    box = sample_uniform_box(
        [1e-4, 1e-4],
        [float(r_max), float(sigma_max)],
        N,
        device,
        dtype,
        method=method,
        seed=None if seed is None else int(seed) + 29,
    )
    r = box[:, 0:1]
    sigma = box[:, 1:2]
    return x, tau, r, sigma


def sample_heston_collocation(
    pinn,
    N: int,
    device,
    dtype,
    method: str = "mc",
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, ...]:
    """(x, v, tau, r, kappa, theta, sigma, rho) for Heston PINNs."""
    x, tau = sample_x_tau(
        pinn.x_min,
        pinn.x_max,
        pinn.T,
        N,
        device,
        dtype,
        method=method,
        seed=seed,
    )
    box = sample_uniform_box(
        [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, -0.95],
        [
            float(pinn.v_max),
            float(pinn.r_max),
            float(pinn.kappa_max),
            float(pinn.theta_max),
            float(pinn.sigma_max),
            0.95,
        ],
        N,
        device,
        dtype,
        method=method,
        seed=None if seed is None else int(seed) + 37,
    )
    v = box[:, 0:1].detach().requires_grad_(True)
    r = box[:, 1:2]
    kappa = box[:, 2:3]
    theta = box[:, 3:4]
    sigma = box[:, 4:5]
    rho = box[:, 5:6]
    return x, v, tau, r, kappa, theta, sigma, rho