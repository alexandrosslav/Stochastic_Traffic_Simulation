r"""Warm-up and route-accounting study for the human-only baseline.

Cumulative mean: $\bar y_k=k^{-1}\sum_{i\le k}y_i$. MSER truncation chooses
$$d^*=\arg\min_{0\le d\le f n}\frac{1}{(n-d)^2}\sum_{i>d}(y_i-\bar y_{d})^2,$$
the truncation that minimises the standard error of the retained mean
(White, 1997 style). Steady state is only accepted when, after $d^*$, a t
interval for the per-seed slopes of $y$ against time contains zero.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ScenarioConfig, SeedTree
from demand import load_workbook_profiles, profile_rates
from models import Highway, TrafficParameters
from simulation import simulate
from validate_human import mean_interval

SECONDS_PER_MINUTE = 60.0
PROFILES = None  # set in each worker by _init_worker
METRICS = {
    "flow_veh_per_h": "Detector flow (veh/h)",
    "speed_kmh": "Detector speed (km/h)",
    "active_vehicles": "Vehicles on the road",
    "boundary_queue": "Boundary waiting queue (vehicles)",
}


def mser_truncation(series, max_fraction):
    """Index of the first retained observation minimising the MSER statistic."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    if n < 4 or not np.all(np.isfinite(y)) or not 0 < max_fraction < 1:
        raise ValueError("need >= 4 finite observations and 0 < max_fraction < 1")
    best, best_d = np.inf, 0
    for d in range(int(max_fraction * n) + 1):
        tail = y[d:]
        statistic = np.sum((tail - tail.mean()) ** 2) / len(tail) ** 2
        if statistic < best:
            best, best_d = statistic, d
    return best_d


def cumulative_mean(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    return np.cumsum(np.where(valid, values, 0.0)) / np.maximum(np.cumsum(valid), 1)


def run_seed(task):
    hour, seed, duration, dt, measurement_config = task
    mainline, ramp = profile_rates(PROFILES, hour, 1)
    result = simulate(
        Highway(), TrafficParameters(), duration=duration, dt=dt, seed=seed,
        record_frames=False, highway_rate=mainline, ramp_rate=ramp,
        measurement_config=measurement_config,
    )
    intervals = result["measurements"]["intervals"]
    minutes = len(intervals)
    bins = np.minimum((np.asarray(result["times"]) // SECONDS_PER_MINUTE).astype(int), minutes - 1)
    active = np.bincount(bins, weights=result["active_counts"], minlength=minutes) / np.bincount(bins, minlength=minutes)
    series = pd.DataFrame({
        "seed": seed, "minute": np.arange(minutes),
        "flow_veh_per_h": [row["flow_veh_per_hour"] for row in intervals],
        "speed_kmh": [np.nan if row["time_mean_speed_kmh"] is None else row["time_mean_speed_kmh"]
                      for row in intervals],
        "active_vehicles": active,
        "boundary_queue": [row["mean_waiting_queue"] for row in intervals],
    })
    waiting = {v.id for queue in result["waiting_queues"].values() for v in queue}
    completed = {v.id for v in result["completed_vehicles"]}
    routes = []
    for route in ("through", "exiting", "entering"):
        group = [v for v in result["vehicles"] if v.route == route]
        routes.append({
            "seed": seed, "route": route, "generated": len(group),
            "still_waiting": sum(v.id in waiting for v in group),
            "admitted": sum(v.id not in waiting for v in group),
            "completed": sum(v.id in completed for v in group),
            "failed_merges": sum(v.failed_merge for v in group),
            "missed_exits": sum(v.missed_exit for v in group),
        })
    return series, routes


def _init_worker(profiles):
    global PROFILES
    PROFILES = profiles


def analyse_warmup(series, max_fraction, confidence):
    rows, curves = [], {}
    for metric in METRICS:
        wide = series.pivot(index="minute", columns="seed", values=metric)
        first = int(wide.notna().all(axis=1).idxmax())
        mean_series = wide.loc[first:].mean(axis=1)
        truncation = first + mser_truncation(mean_series.to_numpy(), max_fraction)
        retained = wide.loc[truncation:]
        slopes = [np.polyfit(retained.index, retained[seed], 1)[0] for seed in retained.columns]
        slope, low, high = mean_interval(slopes, confidence)
        rows.append({
            "metric": metric, "mser_truncation_min": truncation,
            "retained_mean": float(retained.mean().mean()),
            "slope_per_min": slope, "slope_ci_lower": low, "slope_ci_upper": high,
            "steady_state_supported": bool(low <= 0 <= high),
        })
        curves[metric] = (wide, truncation)
    return pd.DataFrame(rows), curves


def plot_warmup(curves, output, hour):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        wide, truncation = curves[metric]
        for seed in wide.columns:
            ax.plot(wide.index + 1, cumulative_mean(wide[seed].to_numpy()), alpha=0.4, linewidth=1)
        ax.plot(wide.index + 1, cumulative_mean(wide.mean(axis=1).to_numpy()),
                color="black", linewidth=2, label="Mean of seeds")
        ax.axvline(truncation, color="red", linestyle="--", label="MSER truncation")
        ax.set_ylabel(f"Cumulative mean\n{label}")
    for ax in axes[-1]:
        ax.set_xlabel("Simulation time (min)")
    axes[0, 0].legend(fontsize="small")
    fig.suptitle(f"{hour:02}:00 demand, empty start, {wide.shape[1]} seeds")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    config = ScenarioConfig()
    s1 = config.stage1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage1_warmup"))
    parser.add_argument("--replications", type=int, default=s1.replications)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    if args.replications < 2:
        parser.error("replications must be at least 2")
    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    tree = SeedTree(config.root_seed)
    seeds = [int(tree.rng(r, "simulation").integers(0, 2**63)) for r in range(args.replications)]
    tasks = [(s1.hour, seed, s1.full_duration_s, config.human_validation.dt_s,
              config.measurements) for seed in seeds]
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(profiles,)
    ) as pool:
        outcomes = list(pool.map(run_seed, tasks))
    series = pd.concat([item[0] for item in outcomes], ignore_index=True)
    routes = pd.DataFrame([row for item in outcomes for row in item[1]])
    summary, curves = analyse_warmup(series, s1.mser_max_fraction, config.human_validation.confidence)

    args.output.mkdir(parents=True, exist_ok=False)
    series.to_csv(args.output / "per_minute_series.csv", index=False)
    routes.to_csv(args.output / "route_accounting.csv", index=False)
    summary.to_csv(args.output / "warmup_summary.csv", index=False)
    plot_warmup(curves, args.output / "warmup_cumulative.png", s1.hour)
    print(summary.round(3).to_string(index=False))
    print(routes.groupby("route").mean(numeric_only=True).drop(columns="seed").round(1).to_string())
    print(f"Saved warm-up study to {args.output}")


if __name__ == "__main__":
    main()
