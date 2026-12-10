r"""Stochastic differential equation tools: Euler-Maruyama and Ornstein-Uhlenbeck.

Human velocity noise (white): $dv = a_{IDM}\,dt + \sigma\,dW_t$, discretised by
Euler-Maruyama (EM) as $v_{k+1}=v_k+a\,\Delta t+\sigma\sqrt{\Delta t}\,Z_k$,
$Z_k\sim N(0,1)$.

Coloured noise (OU): $dv = (a_{IDM}+\xi_t)\,dt$ with
$d\xi_t = -\theta\xi_t\,dt + \sigma_\xi\,dW_t$, $\theta=1/\tau$. The OU process has
the exact transition
$$\xi_{t+\Delta}=\xi_t e^{-\theta\Delta}+s\sqrt{1-e^{-2\theta\Delta}}\,Z,
\qquad s=\sigma_\xi/\sqrt{2\theta},$$
with stationary standard deviation $s$ and
$E[\xi_T]=\xi_0e^{-\theta T}$, $\mathrm{Var}[\xi_T]=s^2(1-e^{-2\theta T})$.

Convergence: for additive noise the EM scheme has strong order 1,
$(E|X_T-X_T^{\Delta}|^2)^{1/2}\le C\Delta t$, and weak order 1. For OU, the EM mean
and variance have closed forms with $\rho=1-\theta\Delta t$:
$E[X_N]=x_0\rho^N$, $\mathrm{Var}[X_N]=\sigma^2\Delta t(1-\rho^{2N})/(1-\rho^2)$,
which gives a noise-free weak-error check.
"""
import numpy as np
import pandas as pd


def ou_stationary_std(theta, sigma):
    return sigma / np.sqrt(2.0 * theta)


def ou_exact_update(x, dt, theta, stationary_std, z):
    """Exact OU transition over dt for standard normal draw(s) z."""
    decay = np.exp(-theta * dt)
    return x * decay + stationary_std * np.sqrt(1.0 - decay**2) * z


def ou_exact_moments(theta, sigma, x0, horizon):
    mean = x0 * np.exp(-theta * horizon)
    variance = sigma**2 / (2 * theta) * (1 - np.exp(-2 * theta * horizon))
    return mean, variance


def em_ou_moments(theta, sigma, x0, horizon, steps):
    """Closed-form mean and variance of the EM scheme for the OU process."""
    dt = horizon / steps
    rho = 1.0 - theta * dt
    mean = x0 * rho**steps
    variance = sigma**2 * dt * (1 - rho ** (2 * steps)) / (1 - rho**2)
    return mean, variance


def em_vs_exact(theta, sigma, x0, horizon, paths, fine_log2, levels, rng):
    """Strong and weak EM errors against the exact OU solution.

    Every level reuses the same fine Brownian increments, so the exact pathwise
    solution $x_0e^{-\\theta T}+\\sigma\\sum_j e^{-\\theta(T-t_j)}\\Delta W_j$ is shared.
    """
    fine_steps = 2**fine_log2
    fine_dt = horizon / fine_steps
    increments = rng.normal(0.0, np.sqrt(fine_dt), size=(paths, fine_steps))
    midpoints = (np.arange(fine_steps) + 0.5) * fine_dt
    exact = x0 * np.exp(-theta * horizon) + sigma * (
        increments @ np.exp(-theta * (horizon - midpoints))
    )
    exact_mean, exact_var = ou_exact_moments(theta, sigma, x0, horizon)
    rows = []
    for level in levels:
        if level >= fine_log2:
            raise ValueError("coarse levels must be below the fine level")
        steps = 2**level
        dt = horizon / steps
        coarse = increments.reshape(paths, steps, -1).sum(axis=2)
        x = np.full(paths, float(x0))
        for k in range(steps):
            x = x - theta * x * dt + sigma * coarse[:, k]
        em_mean, em_var = em_ou_moments(theta, sigma, x0, horizon, steps)
        rows.append({
            "steps": steps, "dt": dt,
            "strong_rms_error": float(np.sqrt(np.mean((x - exact) ** 2))),
            "weak_mean_error": abs(em_mean - exact_mean),
            "weak_variance_error": abs(em_var - exact_var),
            "sample_variance": float(x.var(ddof=1)),
            "em_variance_closed_form": em_var,
        })
    return pd.DataFrame(rows)


def fitted_order(dt, error):
    """Least-squares slope of log(error) against log(dt)."""
    dt, error = np.asarray(dt, dtype=float), np.asarray(error, dtype=float)
    valid = error > 0
    return float(np.polyfit(np.log(dt[valid]), np.log(error[valid]), 1)[0])
