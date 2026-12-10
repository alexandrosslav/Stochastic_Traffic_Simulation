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

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3600.0
HOURS_PER_DAY = 24

# ASSUMPTION: these detector locations represent the model's respective inputs.
MAINLINE_DETECTOR = "0101hrr0197ra"
RAMP_DETECTOR = "0100vwb0199ra"
DETECTORS = (MAINLINE_DETECTOR, RAMP_DETECTOR)


@dataclass(frozen=True)
class DetectorProfile:
    detector: str
    intensity_per_hour: tuple[float, ...]
    speed_kmh: tuple[float, ...]


def _read_hourly_blocks(frame, sheet_name):
    blocks = {}
    current = None
    hour_pattern = re.compile(r"^(\d{2}):00\s*-\s*(\d{2}):59$")
    for label, value in frame.iloc[:, :2].itertuples(index=False, name=None):
        if not isinstance(label, str):
            continue
        header = re.search(r"\bvoor\s+(\S+)\s+\(", label)
        if header:
            detector = header.group(1)
            current = detector if detector in DETECTORS else None
            if current is not None:
                if current in blocks:
                    raise ValueError(f"{sheet_name}: duplicate block for {current}")
                blocks[current] = {}
            continue
        match = hour_pattern.fullmatch(label.strip())
        if current is None or match is None:
            continue
        hour, end_hour = map(int, match.groups())
        if hour != end_hour or hour >= HOURS_PER_DAY:
            raise ValueError(f"{sheet_name}: invalid hour interval {label!r}")
        if hour in blocks[current]:
            raise ValueError(f"{sheet_name}: duplicate hour {hour} for {current}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{sheet_name}: invalid value for {current} at hour {hour}"
            ) from exc
        if not np.isfinite(number) or number < 0:
            raise ValueError(
                f"{sheet_name}: invalid value for {current} at hour {hour}"
            )
        blocks[current][hour] = number
    for detector in DETECTORS:
        if detector not in blocks or set(blocks[detector]) != set(range(HOURS_PER_DAY)):
            raise ValueError(f"{sheet_name}: incomplete hourly data for {detector}")
    return blocks


def load_workbook_profiles(path):
    # ASSUMPTION: the workbook's speed values are in km/h.
    """Load weekday hourly means; speeds are assumed to be in km/h."""
    sheets = pd.read_excel(
        path, sheet_name=["Intensiteit", "Gemiddelde snelheid"], header=None
    )
    intensity = _read_hourly_blocks(sheets["Intensiteit"], "Intensiteit")
    speed = _read_hourly_blocks(sheets["Gemiddelde snelheid"], "Gemiddelde snelheid")
    return {
        detector: DetectorProfile(
            detector,
            tuple(intensity[detector][hour] for hour in range(HOURS_PER_DAY)),
            tuple(speed[detector][hour] for hour in range(HOURS_PER_DAY)),
        )
        for detector in DETECTORS
    }


def profile_rates(profiles, start_hour, n_hours):
    """Build mainline and ramp rates, repeating the weekday profile at midnight."""
    if not isinstance(start_hour, int) or not 0 <= start_hour < HOURS_PER_DAY:
        raise ValueError("start_hour must be an integer from 0 to 23")
    if not isinstance(n_hours, int) or n_hours < 1:
        raise ValueError("n_hours must be a positive integer")
    # ASSUMPTION: the same average weekday profile repeats after midnight.
    hours = [(start_hour + offset) % HOURS_PER_DAY for offset in range(n_hours)]
    return tuple(
        PiecewiseConstantRate(
            [profiles[detector].intensity_per_hour[hour] for hour in hours]
        )
        for detector in DETECTORS
    )


class PiecewiseConstantRate:
    """Rate in veh/s, constant on consecutive intervals of `step` seconds.

    `rates_per_hour` are veh/h values; t = 0 is the start of the first interval.
    """

    def __init__(self, rates_per_hour, step=SECONDS_PER_HOUR):
        self.rates = np.asarray(rates_per_hour, dtype=float) / SECONDS_PER_HOUR
        if (self.rates.ndim != 1 or len(self.rates) == 0
                or not np.all(np.isfinite(self.rates)) or np.any(self.rates < 0)):
            raise ValueError("rates_per_hour must be a non-empty finite nonnegative 1-D array")
        self.step = float(step)
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError("step must be finite and positive")
        self.edges = np.arange(len(self.rates) + 1) * self.step

    @property
    def max_rate(self):
        return float(self.rates.max())

    def __call__(self, t):
        t = np.asarray(t)
        if np.any(~np.isfinite(t)) or np.any(t < 0) or np.any(t >= self.edges[-1]):
            raise ValueError("time must lie within the rate profile")
        idx = (t // self.step).astype(int)
        return self.rates[idx]

    def integral(self, t0, t1):
        """Exact $\\int_{t_0}^{t_1}\\lambda(s)ds$ (zero rate-extension not used)."""
        if not np.isfinite(t0) or not np.isfinite(t1) or not 0 <= t0 <= t1 <= self.edges[-1]:
            raise ValueError("integration interval must lie within the rate profile")
        lo = np.clip(self.edges[:-1], t0, t1)
        hi = np.clip(self.edges[1:], t0, t1)
        return float(np.sum(self.rates * (hi - lo)))


def generate_arrival_times_nhpp(rate_fn, rate_max, duration, rng):
    """Thinning for a rate function `rate_fn(t)` (veh/s) bounded by `rate_max`."""
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(rate_max) or rate_max < 0:
        raise ValueError("rate_max must be finite and nonnegative")
    if isinstance(rate_fn, PiecewiseConstantRate) and duration > rate_fn.edges[-1]:
        raise ValueError("duration exceeds the rate profile")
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
