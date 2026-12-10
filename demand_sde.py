r"""Stochastic demand intensity: a Cox process driven by a mean-reverting SDE.

The arrival intensity is $\lambda(t)=m(t)\,(1+X_t)$ with $m$ the hourly workbook
profile and $X$ an Ornstein-Uhlenbeck process,
$$dX_t=-\kappa X_t\,dt+\sigma_X\,dW_t,\qquad \mathrm{std}(X_\infty)=\sigma_X/\sqrt{2\kappa}.$$
Given the path of $X$, arrivals are a non-homogeneous Poisson process (thinning),
so arrival counts are Cox (doubly stochastic Poisson): with
$\Lambda=\int_0^T\lambda(s)\,ds$,
$$E[N_T]=E[\Lambda],\qquad \mathrm{Var}[N_T]=E[\Lambda]+\mathrm{Var}[\Lambda]\ \ge\ E[N_T].$$
The path is sampled with the exact OU transition and held constant on cells of
`cell_s` seconds (ASSUMPTION); $X$ is clipped to $[-1,\,X_{max}]$ so the intensity
stays nonnegative and bounded for thinning.
"""
import numpy as np
from scipy.signal import lfilter

from demand import PiecewiseConstantRate


def validate_demand_sde(cfg):
    values = (cfg.mean_reversion_per_s, cfg.relative_std, cfg.cell_s, cfg.max_relative_deviation)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("demand SDE parameters must be finite")
    if (cfg.mean_reversion_per_s <= 0 or cfg.relative_std < 0 or cfg.cell_s <= 0
            or cfg.max_relative_deviation < 0):
        raise ValueError("invalid demand SDE parameters")


def ou_path(cfg, n_cells, rng):
    """Exact OU samples at cell starts, started from the stationary law.

    The exact transition is the AR(1) recursion x_k = rho x_{k-1} + s sqrt(1-rho^2) z_k.
    """
    rho = np.exp(-cfg.mean_reversion_per_s * cfg.cell_s)
    innovations = cfg.relative_std * rng.normal(size=n_cells)
    innovations[1:] *= np.sqrt(1.0 - rho**2)
    x = lfilter([1.0], [1.0, -rho], innovations)
    return np.clip(x, -1.0, cfg.max_relative_deviation)


def cox_rate(base, cfg, rng):
    """Piecewise-constant stochastic intensity around the hourly profile `base`."""
    validate_demand_sde(cfg)
    cells_per_step = base.step / cfg.cell_s
    if abs(cells_per_step - round(cells_per_step)) > 1e-9 or cells_per_step < 1:
        raise ValueError("cell_s must divide the profile step")
    per_hour = np.repeat(base.rates * 3600.0, int(round(cells_per_step)))
    deviation = ou_path(cfg, len(per_hour), rng)
    return PiecewiseConstantRate(per_hour * (1.0 + deviation), step=cfg.cell_s)


def integrated_intensity_variance(cfg, base_rate_per_s, horizon_s):
    """Var of Lambda for a constant profile m and the discretised OU path (no clipping)."""
    n = int(round(horizon_s / cfg.cell_s))
    rho = np.exp(-cfg.mean_reversion_per_s * cfg.cell_s)
    lags = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    covariance = cfg.relative_std**2 * rho**lags
    return float((base_rate_per_s * cfg.cell_s) ** 2 * covariance.sum())
