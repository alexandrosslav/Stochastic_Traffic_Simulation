r"""Levy-type disturbances: AV phantom braking and lane-blocking incidents.

Levy-Ito decomposition. Every Levy process can be written as
$$X_t=bt+\sigma W_t+\int_{0}^{t}\!\!\int_{|x|\le 1}x\,\tilde N(ds,dx)
+\int_{0}^{t}\!\!\int_{|x|>1}x\,N(ds,dx),$$
a drift, a Brownian part, compensated small jumps and large jumps, where $N$ is a
Poisson random measure with intensity $ds\,\nu(dx)$ and $\tilde N=N-ds\,\nu(dx)$.

In this model the car-following dynamics of an AV are
$$dv_t=\big[a_{IDM}(s_t,v_t,\Delta v_t)+J_t\big]dt+\sigma\,dW_t,$$
where $\sigma W$ is the (optional) Brownian part and $J_t$ is a finite-activity
pure-jump part: the marked Poisson random measure $N(ds,dd,d\tau)$ on on-road
time $s$ with intensity $\lambda\,ds\,F(dd,d\tau)$ (rate $\lambda$ per AV-hour,
brake depth $d$ and duration $\tau$ drawn from $F$). Each mark produces a
braking pulse $-d\,\mathbf 1[s_i\le s<s_i+\tau_i]$; overlapping pulses use the
largest depth (ASSUMPTION). Because the activity is finite no compensation is
needed, the drift $b$ is absorbed in $a_{IDM}$, and the cumulative velocity loss
$C_t=\sum_{i\le N_t}d_i\tau_i$ is a compound-Poisson process with
$E[C_t]=\lambda t\,E[d]E[\tau]$ and $\mathrm{Var}[C_t]=\lambda t\,E[d^2]E[\tau^2]$.

Lane-blocking incidents are a second, independent compound-Poisson process: a
Poisson stream (rate per hour) of marks (lane, position, duration) with the
duration exponential, clipped to a maximum. A blocker is a stationary vehicle that
acts as a leader; it cannot be bypassed unless discretionary lane changes are on.
Conflicts with blockers are excluded from the TTC episode counts.
"""
from dataclasses import dataclass

import numpy as np

from models import Vehicle

SECONDS_PER_HOUR = 3600.0
BLOCKER_ROUTE = "incident"


def validate_phantom(cfg):
    values = (cfg.rate_per_av_hour, cfg.max_on_road_s, cfg.depth_min_mps2,
              cfg.depth_max_mps2, cfg.duration_min_s, cfg.duration_max_s)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("phantom-braking parameters must be finite")
    if (cfg.rate_per_av_hour < 0 or cfg.max_on_road_s <= 0
            or not 0 < cfg.depth_min_mps2 <= cfg.depth_max_mps2
            or not 0 < cfg.duration_min_s <= cfg.duration_max_s):
        raise ValueError("invalid phantom-braking parameters")


def sample_phantom_events(rng, cfg):
    """Marked Poisson events in on-road time: tuple of (start_s, end_s, depth_mps2)."""
    count = rng.poisson(cfg.rate_per_av_hour * cfg.max_on_road_s / SECONDS_PER_HOUR)
    starts = np.sort(rng.uniform(0.0, cfg.max_on_road_s, size=count))
    depths = rng.uniform(cfg.depth_min_mps2, cfg.depth_max_mps2, size=count)
    durations = rng.uniform(cfg.duration_min_s, cfg.duration_max_s, size=count)
    return tuple(
        (float(s), float(s + d), float(depth))
        for s, d, depth in zip(starts, durations, depths)
    )


def phantom_deceleration(events, age):
    """Largest depth among pulses active at on-road time `age` (0 if none)."""
    return max((depth for start, end, depth in events if start <= age < end), default=0.0)


@dataclass(frozen=True)
class Incident:
    start_s: float
    end_s: float
    lane: int
    x: float


def validate_incidents(cfg):
    values = (cfg.rate_per_hour, cfg.mean_duration_s, cfg.max_duration_s, cfg.margin_m)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("incident parameters must be finite")
    if (cfg.rate_per_hour < 0 or cfg.mean_duration_s <= 0
            or cfg.max_duration_s < cfg.mean_duration_s or cfg.margin_m < 0):
        raise ValueError("invalid incident parameters")


def sample_incidents(rng, cfg, highway, duration):
    """Poisson incidents over [0, duration): uniform lane and position, exponential length."""
    count = rng.poisson(cfg.rate_per_hour * duration / SECONDS_PER_HOUR)
    low, high = highway.entrance + cfg.margin_m, highway.exit - cfg.margin_m
    if count and low >= high:
        raise ValueError("incident margin leaves no room inside the weaving section")
    starts = np.sort(rng.uniform(0.0, duration, size=count))
    lengths = np.minimum(rng.exponential(cfg.mean_duration_s, size=count), cfg.max_duration_s)
    lanes = rng.integers(0, 4, size=count)
    positions = rng.uniform(low, high, size=count) if count else []
    return [
        Incident(float(s), float(s + d), int(lane), float(x))
        for s, d, lane, x in zip(starts, lengths, lanes, positions)
    ]


def make_blocker(incident, index):
    """Stationary vehicle that represents a blocked lane (negative id)."""
    return Vehicle(
        id=-1 - index, x=incident.x, v=0.0, lane=incident.lane,
        route=BLOCKER_ROUTE, arrival_time=incident.start_s, blocker=True,
    )
