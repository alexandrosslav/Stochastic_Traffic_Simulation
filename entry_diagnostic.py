"""Measure how mainline vehicles are admitted, without changing the model.

The adaptive entry rule (`traffic.can_enter`) admits a vehicle at the largest
speed that is safe for the closest leader in its lane. This script wraps the
rule to record the admission speed and compares the resulting per-lane
admission rate with the IDM lane capacity.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulation
import traffic
from capacity import lane_capacity
from config import ScenarioConfig, SeedTree
from demand import load_workbook_profiles, profile_rates
from models import Highway, TrafficParameters, Vehicle
from simulation import simulate
from validate_human import mean_interval

KMH_PER_MPS = 3.6
SECONDS_PER_HOUR = 3600.0
MAINLINE_LANES = (1, 2, 3)


def run_recorded(hour, seed, profiles, duration, dt):
    """Run one simulation and return admitted mainline vehicles as (time, lane, speed, nominal)."""
    clock = [0.0]
    records = []
    original_arrivals, original_entry = simulation.process_arrivals, traffic.can_enter

    def arrivals(t, *args):
        clock[0] = t
        return original_arrivals(t, *args)

    def entry(vehicle, active_vehicles, traffic_parameters=None):
        speed = original_entry(vehicle, active_vehicles, traffic_parameters)
        if speed is not None and vehicle.route != "entering":
            records.append((clock[0], vehicle.lane, speed, vehicle.v))
        return speed

    simulation.process_arrivals, traffic.can_enter = arrivals, entry
    try:
        mainline, ramp = profile_rates(profiles, hour, 1)
        simulate(
            Highway(), TrafficParameters(), duration=duration, dt=dt, seed=seed,
            record_frames=False, highway_rate=mainline, ramp_rate=ramp,
        )
    finally:
        simulation.process_arrivals, traffic.can_enter = original_arrivals, original_entry
    return pd.DataFrame(records, columns=["time_s", "lane", "entry_speed_mps", "nominal_speed_mps"])


def main():
    config = ScenarioConfig()
    s1 = config.stage1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage1_entry"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    tree = SeedTree(config.root_seed)
    seeds = [int(tree.rng(r, "simulation").integers(0, 2**63)) for r in range(s1.replications)]
    window = s1.profile_duration_s - s1.entry_discard_s
    capacity, _ = lane_capacity(Vehicle(0, 0.0, 0.0, 1, "through", 0.0))
    rows, speeds = [], []
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        admitted = run_recorded(
            s1.hour, seed, profiles, s1.profile_duration_s, config.human_validation.dt_s
        )
        admitted = admitted[admitted["time_s"] >= s1.entry_discard_s]
        speeds.append(admitted)
        for lane in MAINLINE_LANES:
            lane_rows = admitted[admitted["lane"] == lane]
            relative = lane_rows["entry_speed_mps"] / lane_rows["nominal_speed_mps"]
            rows.append({
                "seed": seed, "lane": lane,
                "admission_rate_veh_per_h": len(lane_rows) * SECONDS_PER_HOUR / window,
                "median_entry_speed_kmh": lane_rows["entry_speed_mps"].median() * KMH_PER_MPS,
                "share_below_half_nominal": float((relative < 0.5).mean()),
                "share_at_nominal": float((relative >= 1.0 - 1e-9).mean()),
            })
    table = pd.DataFrame(rows)
    summary = table.drop(columns="seed").groupby("lane").mean()
    demand = profile_rates(profiles, s1.hour, 1)[0].rates[0] * SECONDS_PER_HOUR / len(MAINLINE_LANES)
    summary["demand_per_lane_veh_per_h"] = demand
    summary["idm_lane_capacity_veh_per_h"] = capacity
    summary["admission_over_capacity"] = summary["admission_rate_veh_per_h"] / capacity
    interval = mean_interval(
        table.groupby("seed")["admission_rate_veh_per_h"].mean(), config.human_validation.confidence
    )
    args.output.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.output / "entry_by_seed_and_lane.csv", index=False)
    summary.to_csv(args.output / "entry_summary.csv")
    pooled = pd.concat(speeds)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(pooled["entry_speed_mps"] * KMH_PER_MPS, bins=40, color="tab:blue")
    ax.axvline(pooled["nominal_speed_mps"].iloc[0] * KMH_PER_MPS, color="red", linestyle="--",
               label="Nominal entry speed")
    ax.set_xlabel("Admission speed of mainline vehicles (km/h)")
    ax.set_ylabel("Admitted vehicles (all seeds)")
    ax.set_title(f"{s1.hour:02}:00 adaptive entry rule, {s1.replications} seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "entry_speeds.png", dpi=200)
    plt.close(fig)
    print(summary.round(3).to_string())
    print("Mean admission rate per lane (veh/h) and 95% t interval:", np.round(interval, 1))
    print(f"Saved entry diagnostics to {args.output}")


if __name__ == "__main__":
    main()
