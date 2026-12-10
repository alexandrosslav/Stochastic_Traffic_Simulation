"""Exploratory human-only validation; no model parameters are calibrated.

For replication observations $x_i$, the interval is
$\\bar x \\pm t_{1-\\alpha/2,n-1}s/\\sqrt n$. The paired comparison applies
the same formula to differences between matched simulation seeds.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import ScenarioConfig, SeedTree
from demand import MAINLINE_DETECTOR, RAMP_DETECTOR, load_workbook_profiles, profile_rates
from models import DrivingParameters, Highway, TrafficParameters
from simulation import simulate


def mean_interval(values, confidence):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("confidence interval requires at least two finite observations")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    mean = float(values.mean())
    margin = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * (
        values.std(ddof=1) / np.sqrt(len(values))
    )
    return mean, float(mean - margin), float(mean + margin)


def paired_comparison(baseline, candidate, confidence):
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if baseline.shape != candidate.shape:
        raise ValueError("paired samples must have the same shape")
    differences = candidate - baseline
    mean, lower, upper = mean_interval(differences, confidence)
    # A constant difference has zero estimated standard error; a t-test is undefined.
    p_value = (
        float(stats.ttest_rel(candidate, baseline).pvalue)
        if np.std(differences, ddof=1) > 0 else None
    )
    return mean, lower, upper, p_value


def run_one(hour, seed, profiles, config, *, dt, fixed_entry=False):
    highway_rate, ramp_rate = profile_rates(profiles, hour, 1)
    highway = Highway()
    traffic = TrafficParameters(fixed_highway_entry=fixed_entry)
    # With all stochastic driving disabled, policy changes do not consume RNG draws.
    driving = DrivingParameters()
    started = time.perf_counter()
    result = simulate(
        highway, traffic, duration=config.human_validation.duration_s, dt=dt,
        seed=seed, p=driving, record_frames=False,
        highway_rate=highway_rate, ramp_rate=ramp_rate,
        measurement_config=config.measurements,
    )
    elapsed = time.perf_counter() - started
    measurements = result["measurements"]
    intervals = measurements["intervals"]
    counts = sum(row["count"] for row in intervals)
    speed_sum = sum(
        row["count"] * row["time_mean_speed_kmh"]
        for row in intervals if row["count"]
    )
    duration = config.human_validation.duration_s
    vehicles = result["vehicles"]
    sample = {
        "hour": hour,
        "seed": seed,
        "dt_s": dt,
        "entry": "fixed_speed" if fixed_entry else "adaptive",
        "generated": len(vehicles),
        "completed": len(result["completed_vehicles"]),
        "unfinished": len(vehicles) - len(result["completed_vehicles"]),
        "final_boundary_queue": result["queue_lengths"][-1],
        "mean_boundary_queue": sum(
            row["mean_waiting_queue"] * (row["end_s"] - row["start_s"])
            for row in intervals
        ) / duration,
        "failed_merges": sum(v.failed_merge for v in vehicles),
        "missed_exits": sum(v.missed_exit for v in vehicles),
        "detector_flow_veh_per_h": counts * 3600 / duration,
        "detector_speed_kmh": speed_sum / counts if counts else None,
        "runtime_s": elapsed,
    }
    # Route, ID and arrival time are not modified during the simulation.
    arrivals = [(v.id, v.arrival_time, v.route) for v in vehicles]
    return sample, intervals, arrivals


def make_plots(output, profiles, samples, trajectories):
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    hours = sorted(set(row["hour"] for row in samples))
    for metric, ax, ylabel in (
        ("detector_flow_veh_per_h", axes[0], "Flow (veh/h)"),
        ("detector_speed_kmh", axes[1], "Spot speed (km/h)"),
    ):
        ax.plot(hours, [
            np.mean([row[metric] for row in samples if row["hour"] == hour])
            for hour in hours
        ], "o-", label="Simulated mixed-lane detector")
        observed = (
            profiles[MAINLINE_DETECTOR].intensity_per_hour
            if metric == "detector_flow_veh_per_h"
            else profiles[MAINLINE_DETECTOR].speed_kmh
        )
        ax.plot(hours, [observed[h] for h in hours], "s--",
                label="Workbook assumed mainline")
        ax.set_ylabel(ylabel)
        ax.legend()
    axes[-1].set_xlabel("Weekday hour (start)")
    fig.suptitle("Exploratory comparison: detector locations are not verified")
    fig.tight_layout()
    fig.savefig(output / "hourly_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for seed, intervals in trajectories:
        total, duration = 0.0, 0.0
        cumulative = []
        for row in intervals:
            length = row["end_s"] - row["start_s"]
            duration += length
            total += row["mean_waiting_queue"] * length
            cumulative.append(total / duration)
        ax.plot([row["end_s"] / 60 for row in intervals], cumulative,
                label=f"Seed {seed}")
    ax.set_xlabel("Simulation time (min)")
    ax.set_ylabel("Cumulative mean boundary queue (vehicles)")
    ax.set_title("08:00 demand: empty-start warm-up diagnostic")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "warmup_queue.png", dpi=200)
    plt.close(fig)


def main():
    config = ScenarioConfig()
    validation = config.human_validation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage1_human_validation"))
    parser.add_argument("--replications", type=int, default=validation.replications)
    parser.add_argument("--duration", type=float, default=validation.duration_s)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    if args.replications < 2 or not np.isfinite(args.duration) or not 0 < args.duration <= 3600:
        parser.error("replications must be >= 2 and duration must be in (0, 3600]")
    validation.replications = args.replications
    validation.duration_s = args.duration
    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    tree = SeedTree(config.root_seed)
    seeds = [
        int(tree.rng(replication, "simulation").integers(0, 2**63))
        for replication in range(validation.replications)
    ]
    samples, baseline_08, trajectories = [], {}, []
    for hour in validation.hours:
        for seed in seeds:
            print(f"Baseline {hour:02}:00 seed {seed}", flush=True)
            sample, intervals, arrivals = run_one(
                hour, seed, profiles, config, dt=validation.dt_s,
            )
            samples.append(sample)
            if hour == 8:
                baseline_08[seed] = (sample, arrivals)
                trajectories.append((seed, intervals))

    comparisons = []
    for label, dt, fixed in (
        ("fixed_speed_entry", validation.dt_s, True),
        ("coarser_dt", validation.candidate_dt_s, False),
    ):
        alternative = []
        for seed in seeds:
            print(f"{label} 08:00 seed {seed}", flush=True)
            sample, _, arrivals = run_one(
                8, seed, profiles, config, dt=dt, fixed_entry=fixed,
            )
            if arrivals != baseline_08[seed][1]:
                raise RuntimeError("paired runs do not have identical generated arrivals")
            alternative.append(sample)
        for metric in ("detector_flow_veh_per_h", "detector_speed_kmh",
                       "mean_boundary_queue", "failed_merges", "runtime_s"):
            mean, lower, upper, p_value = paired_comparison(
                [baseline_08[seed][0][metric] for seed in seeds],
                [row[metric] for row in alternative],
                validation.confidence,
            )
            comparisons.append({
                "comparison": label, "metric": metric, "mean_difference": mean,
                "ci_lower": lower, "ci_upper": upper,
                "paired_t_p_value": p_value,
            })

    summaries = []
    for hour in validation.hours:
        rows = [row for row in samples if row["hour"] == hour]
        for metric in ("detector_flow_veh_per_h", "detector_speed_kmh",
                       "mean_boundary_queue", "final_boundary_queue",
                       "unfinished", "failed_merges"):
            mean, lower, upper = mean_interval(
                [row[metric] for row in rows], validation.confidence,
            )
            summaries.append({
                "hour": hour, "metric": metric, "mean": mean,
                "ci_lower": lower, "ci_upper": upper,
                "workbook_mainline_flow_veh_per_h": profiles[MAINLINE_DETECTOR].intensity_per_hour[hour],
                "workbook_mainline_speed_kmh": profiles[MAINLINE_DETECTOR].speed_kmh[hour],
                "workbook_ramp_flow_veh_per_h": profiles[RAMP_DETECTOR].intensity_per_hour[hour],
                "workbook_ramp_speed_kmh": profiles[RAMP_DETECTOR].speed_kmh[hour],
            })
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(samples).to_csv(args.output / "replications.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output / "hourly_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.output / "paired_comparisons.csv", index=False)
    make_plots(args.output, profiles, samples, trajectories)
    print(f"Results saved in {args.output}")
    print("Exploratory empty-start runs; no steady-state warm-up is asserted.")
    print("The mixed-lane detector and assumed workbook mappings are not verified equivalents.")


if __name__ == "__main__":
    main()
