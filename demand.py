r"""Time-varying demand: non-homogeneous Poisson arrivals by thinning.

Equations
---------
Arrival counts on $[t_0,t_1]$ are Poisson with mean
$\Lambda(t_0,t_1)=\int_{t_0}^{t_1}\lambda(s)\,ds$.

Thinning (Lewis-Shedler): with $\lambda(t)\le\lambda_{max}$, draw a homogeneous
process of rate $\lambda_{max}$ and keep a candidate at time $t$ with
probability $\lambda(t)/\lambda_{max}$.

The hourly workbook means define a piecewise-constant $\lambda(t)$
# ASSUMPTION: intensity is constant within each hour (no interpolation).
"""
from __future__ import annotations

import numpy as np

SECONDS_PER_HOUR = 3600.0


class PiecewiseConstantRate:
    """Rate in veh/s, constant on consecutive intervals of `step` seconds.

    `rates_per_hour` are veh/h values; t = 0 is the start of the first interval.
    """

    def __init__(self, rates_per_hour, step=SECONDS_PER_HOUR):
        self.rates = np.asarray(rates_per_hour, dtype=float) / SECONDS_PER_HOUR
        if self.rates.ndim != 1 or len(self.rates) == 0 or np.any(self.rates < 0):
            raise ValueError("rates_per_hour must be a non-empty nonnegative 1-D array")
        self.step = float(step)
        self.edges = np.arange(len(self.rates) + 1) * self.step

    @property
    def max_rate(self):
        return float(self.rates.max())

    def __call__(self, t):
        idx = np.minimum(
            (np.asarray(t) // self.step).astype(int), len(self.rates) - 1
        )
        return self.rates[idx]

    def integral(self, t0, t1):
        """Exact $\\int_{t_0}^{t_1}\\lambda(s)ds$ (zero rate-extension not used)."""
        lo = np.clip(self.edges[:-1], t0, t1)
        hi = np.clip(self.edges[1:], t0, t1)
        return float(np.sum(self.rates * (hi - lo)))


def generate_arrival_times_nhpp(rate_fn, rate_max, duration, rng):
    """Thinning for a rate function `rate_fn(t)` (veh/s) bounded by `rate_max`."""
    if rate_max <= 0:
        return []

    arrivals = []
    t = 0.0
    while True:
        t += rng.exponential(scale=1 / rate_max)
        if t >= duration:
            break
        # One uniform per candidate, always drawn, so streams stay aligned.
        if rng.random() * rate_max < float(rate_fn(t)):
            arrivals.append(t)
    return arrivals
