"""
Scrambled Sobol' quasi-Monte Carlo helpers for PINN collocation sampling.

Used to replace ``torch.rand`` / ``torch.randn`` draws in Bergomi interior
sampling with low-discrepancy points (inverse-CDF mapped). Each call should
pass a fresh ``seed`` (e.g. epoch index) so successive batches are scrambled
independently rather than repeating the same Sobol' block.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

try:
    from scipy.stats import beta as _scipy_beta
    from scipy.stats import norm as _scipy_norm
    from scipy.stats import qmc as _scipy_qmc
except ImportError:  # pragma: no cover
    _scipy_beta = None
    _scipy_norm = None
    _scipy_qmc = None


def _next_power_of_two(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def sobol_uniform(
    n: int,
    d: int,
    seed: Optional[int] = None,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """
    Scrambled Sobol' points in (0, 1)^d as a ``(n, d)`` torch tensor.

    Raises
    ------
    ImportError
        If SciPy is unavailable.
    """
    if _scipy_qmc is None:
        raise ImportError("scipy is required for Sobol' collocation sampling")

    n = int(n)
    d = int(d)
    if n <= 0 or d <= 0:
        raise ValueError("n and d must be positive")

    n_pow2 = _next_power_of_two(n)
    engine = _scipy_qmc.Sobol(d=d, scramble=True, seed=seed)
    try:
        engine.fast_forward(1)
    except Exception:
        pass
    u = engine.random(n_pow2)[:n]
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    t = torch.tensor(u, device=device, dtype=dtype if dtype is not None else torch.float32)
    return t


def sobol_standard_normal(
    n: int,
    d: int,
    seed: Optional[int] = None,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Scrambled Sobol' → N(0,1) via inverse CDF, shape ``(n, d)``."""
    if _scipy_norm is None:
        raise ImportError("scipy is required for Sobol' normal sampling")
    u = sobol_uniform(n, d, seed=seed, device="cpu", dtype=torch.float64)
    z = _scipy_norm.ppf(u.numpy())
    return torch.tensor(
        z, device=device, dtype=dtype if dtype is not None else torch.float32
    )


def sobol_beta(
    n: int,
    a: float,
    b: float,
    seed: Optional[int] = None,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Scrambled Sobol' → Beta(a, b), shape ``(n, 1)``."""
    if _scipy_beta is None:
        raise ImportError("scipy is required for Sobol' Beta sampling")
    u = sobol_uniform(n, 1, seed=seed, device="cpu", dtype=torch.float64)
    x = _scipy_beta.ppf(u.numpy().ravel(), float(a), float(b))
    return torch.tensor(
        x, device=device, dtype=dtype if dtype is not None else torch.float32
    ).view(-1, 1)


def affine_from_unit(u: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Map unit interval samples to ``[low, high]``."""
    return float(low) + (float(high) - float(low)) * u
