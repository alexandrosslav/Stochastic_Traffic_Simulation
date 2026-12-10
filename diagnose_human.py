"""Reproduce exploratory human-only entry and weaving diagnostics."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ScenarioConfig, SeedTree
from demand import PiecewiseConstantRate, load_workbook_profiles, profile_rates
from models import DrivingParameters, Highway, TrafficParameters
from simulation import simulate
from validate_human import mean_interval, paired_comparison


def summarize(result):
    """Summarize boundary queues and detector observations without altering traffic."""
    vehicles = result["vehicles"]
    queues = result["waiting_queues"]
    pending = result["pending_vehicles"]
    intervals = result["measurements"]["intervals"]
    crossings = sum(interval["count"] for interval in intervals)
    speed_sum = sum(
        interval["count"] * interval["time_mean_speed_kmh"]
        for interval in intervals if interval["count"]
    )
    duration = result["times"][-1]
    return {
        "generated_mainline": sum(v.route != "entering" for v in vehicles),
        "generated_ramp": sum(v.route == "entering" for v in vehicles),
        "waiting_mainline": sum(len(queues[lane]) for lane in (1, 2, 3)),
        "waiting_ramp": len(queues[0]),
        **{f"waiting_lane_{lane}": len(queues[lane]) for lane in range(4)},
        "pending": len(pending),
        "completed": len(result["completed_vehicles"]),
        "active": len(result["active_vehicles"]),
        "failed_merges": sum(v.failed_merge for v in vehicles),
        "missed_exits": sum(v.missed_exit for v in vehicles),
        "detector_flow_veh_per_h": crossings * 3600 / duration,
        "detector_speed_kmh": speed_sum / crossings if crossings else None,
    }


def run_case(case, seed, profiles, config, hour, duration):
    mainline_rate, ramp_rate = profile_rates(profiles, hour, 1)
    if case == "no_ramp":
        ramp_rate = PiecewiseConstantRate([0])
    traffic = TrafficParameters(
        fixed_highway_entry=case == "fixed_entry",
        exit_probability=0.0 if case == "no_exits" else TrafficParameters().exit_probability,
    )
    result = simulate(
        Highway(), traffic, duration=duration, dt=config.human_validation.dt_s,
        seed=seed, p=DrivingParameters(), record_frames=False,
        highway_rate=mainline_rate, ramp_rate=ramp_rate,
        measurement_config=config.measurements,
    )
    mainline_arrivals = [v.arrival_time for v in result["vehicles"] if v.route != "entering"]
    return summarize(result), mainline_arrivals


def main():
    config = ScenarioConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hour", type=int, default=8, help="workbook hour (default: 8)")  # ASSUMPTION
    parser.add_argument("--duration", type=float, default=config.human_validation.duration_s)
    parser.add_argument("--replications", type=int, default=config.human_validation.replications)
    parser.add_argument("--output", type=Path, default=Path("figures/stage1_boundary_diagnostics"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    if (not 0 <= args.hour < 24 or not np.isfinite(args.duration)
            or not 0 < args.duration <= 3600 or args.replications < 2):
        parser.error("hour must be 0..23, duration in (0, 3600], and replications >= 2")

    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    tree = SeedTree(config.root_seed)
    seeds = [
        int(tree.rng(replication, "simulation").integers(0, 2**63))
        for replication in range(args.replications)
    ]
    cases = ("baseline", "fixed_entry", "no_ramp", "no_exits")
    samples = []
    for seed in seeds:
        expected_arrivals = None
        for case in cases:
            print(f"{case}: seed {seed}", flush=True)
            sample, arrivals = run_case(case, seed, profiles, config, args.hour, args.duration)
            if expected_arrivals is None:
                expected_arrivals = arrivals
            elif arrivals != expected_arrivals:
                raise RuntimeError("mainline arrivals differ across diagnostic cases")
            samples.append({"case": case, "seed": seed, **sample})

    frame = pd.DataFrame(samples)
    metrics = (
        "waiting_mainline", "waiting_ramp", "completed",
        "failed_merges", "missed_exits", "detector_flow_veh_per_h",
        "detector_speed_kmh",
    )
    if frame[list(metrics)].isna().any().any():
        raise ValueError("no detector crossings in at least one diagnostic run")
    comparisons = []
    baseline = frame[frame["case"] == "baseline"].set_index("seed").loc[seeds]
    for case in cases[1:]:
        candidate = frame[frame["case"] == case].set_index("seed").loc[seeds]
        for metric in metrics:
            mean, low, high, p_value = paired_comparison(
                baseline[metric], candidate[metric], config.human_validation.confidence
            )
            comparisons.append({
                "case": case, "metric": metric, "mean_difference": mean,
                "ci_lower": low, "ci_upper": high, "paired_t_p_value": p_value,
            })

    args.output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.output / "replications.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.output / "paired_comparisons.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, ylabel in (
        (axes[0], "waiting_mainline", "Final mainline boundary queue (vehicles)"),
        (axes[1], "failed_merges", "Failed merges (vehicles/run)"),
    ):
        intervals = [
            mean_interval(frame.loc[frame["case"] == case, metric], config.human_validation.confidence)
            for case in cases
        ]
        means = [value[0] for value in intervals]
        ax.bar(cases, means, yerr=[
            [value[0] - value[1] for value in intervals],
            [value[2] - value[0] for value in intervals],
        ], capsize=3)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle(f"{args.hour:02}:00 demand, {args.duration / 60:g} min, {args.replications} seeds")
    fig.tight_layout()
    fig.savefig(args.output / "boundary_diagnostics.png", dpi=200)
    plt.close(fig)
    print(f"Saved diagnostics to {args.output}")


if __name__ == "__main__":
    main()
