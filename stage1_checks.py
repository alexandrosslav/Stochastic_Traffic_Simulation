"""Stage 1 checks that do not change traffic behavior.

1. Workbook detector identity from the Overzicht sheet (coordinates, lanes).
2. Hourly demand versus the IDM equilibrium capacity of the model geometry.
3. Runtime profile of `simulate`.
"""
import argparse
import cProfile
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import pstats
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from capacity import implied_time_headway, lane_capacity, lane_flow
from config import ScenarioConfig, SeedTree
from demand import (
    DETECTORS, MAINLINE_DETECTOR, RAMP_DETECTOR, load_workbook_profiles, profile_rates,
)
from models import Highway, TrafficParameters, Vehicle
from simulation import simulate

EARTH_RADIUS_M = 6_371_000.0
KMH_PER_MPS = 3.6


def haversine_m(lat1, lon1, lat2, lon2):
    d_lat, d_lon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(d_lat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(d_lon / 2) ** 2
    return 2 * EARTH_RADIUS_M * atan2(sqrt(a), sqrt(1 - a))


def workbook_identity(path, profiles):
    """Locations listed in the workbook, with distance to the assumed mainline detector."""
    sheet = pd.read_excel(path, sheet_name="Overzicht", header=None)
    header = sheet.index[sheet[0] == "Volgnummer"][0]
    table = sheet.iloc[header + 1:, :5].copy()
    table.columns = ["index", "id", "name", "latitude", "longitude"]
    table["latitude"] = pd.to_numeric(table["latitude"])
    table["longitude"] = pd.to_numeric(table["longitude"])
    ref = table[table["name"] == MAINLINE_DETECTOR].iloc[0]
    table["distance_to_assumed_mainline_m"] = [
        haversine_m(ref.latitude, ref.longitude, row.latitude, row.longitude)
        for row in table.itertuples()
    ]
    table["lane_label"] = table["name"].str.extract(r"rstr (\d+)$")
    table["has_hourly_block"] = table["name"].isin(DETECTORS)
    table["daily_total_veh"] = [
        sum(profiles[name].intensity_per_hour) if name in profiles else np.nan
        for name in table["name"]
    ]
    return table.drop(columns="index")


def capacity_table(profiles, traffic, lanes):
    template = Vehicle(0, 0.0, 0.0, 1, "through", 0.0)
    cap, cap_speed = lane_capacity(template)
    main, ramp = profiles[MAINLINE_DETECTOR], profiles[RAMP_DETECTOR]
    rows = []
    for hour in range(24):
        main_flow, ramp_flow = main.intensity_per_hour[hour], ramp.intensity_per_hour[hour]
        speed = main.speed_kmh[hour] / KMH_PER_MPS
        per_lane = main_flow / lanes.mainline
        through = (1 - traffic.exit_probability) * main_flow + ramp_flow
        rows.append({
            "hour": hour,
            "mainline_flow_veh_per_h": main_flow,
            "ramp_flow_veh_per_h": ramp_flow,
            "through_demand_veh_per_h": through,
            "exit_demand_veh_per_h": traffic.exit_probability * main_flow,
            "approach_capacity_veh_per_h": lanes.mainline * cap,
            "continuing_capacity_veh_per_h": lanes.continuing * cap,
            "exit_capacity_veh_per_h": lanes.exit * cap,
            "through_demand_over_capacity": through / (lanes.continuing * cap),
            "mainline_per_lane_flow_veh_per_h": per_lane,
            "idm_flow_at_observed_speed_veh_per_h": float(lane_flow(
                speed, template.desired_speed, template.time_headway,
                template.min_gap, template.length,
            )) if speed < template.desired_speed else np.nan,
            "implied_time_headway_s": implied_time_headway(per_lane, speed, template),
        })
    return pd.DataFrame(rows), cap, cap_speed


def plot_capacity(table, cap, output, lanes):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(table["hour"], table["mainline_flow_veh_per_h"], "o-", label="Mainline demand (3 lanes)")
    ax.plot(table["hour"], table["through_demand_veh_per_h"], "s-", label="Through demand after exit")
    ax.axhline(lanes.continuing * cap, color="red", linestyle="--",
               label=f"IDM capacity, {lanes.continuing} continuing lanes")
    ax.axhline(lanes.mainline * cap, color="gray", linestyle=":",
               label=f"IDM capacity, {lanes.mainline} approach lanes")
    ax.set_xlabel("Weekday hour (start)")
    ax.set_ylabel("Flow (veh/h)")
    ax.set_title("Workbook-driven demand versus model lane capacity")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def profile_simulation(config, profiles, top):
    mainline, ramp = profile_rates(profiles, config.stage1.hour, 1)
    seed = int(SeedTree(config.root_seed).rng(0, "simulation").integers(0, 2**63))

    def run(measured):
        return simulate(
            Highway(), TrafficParameters(), duration=config.stage1.profile_duration_s,
            dt=config.human_validation.dt_s, seed=seed, record_frames=False,
            highway_rate=mainline, ramp_rate=ramp,
            measurement_config=config.measurements if measured else None,
        )

    timings = {}
    for label, measured in (("without_measurements", False), ("with_measurements", True)):
        started = time.perf_counter()
        run(measured)
        timings[label] = time.perf_counter() - started
    profiler = cProfile.Profile()
    profiler.enable()
    run(False)
    profiler.disable()
    stats = pstats.Stats(profiler)
    total = stats.total_tt
    rows = [
        {"function": f"{Path(file).name}:{line}:{name}", "calls": nc,
         "own_time_s": tt, "cumulative_s": ct, "cumulative_share": ct / total}
        for (file, line, name), (_, nc, tt, ct, _) in stats.stats.items()
        if Path(file).parent == Path(__file__).resolve().parent
    ]
    rows.sort(key=lambda row: row["cumulative_s"], reverse=True)
    return timings, pd.DataFrame(rows[:top])


def main():
    config = ScenarioConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage1_checks"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    root = Path(__file__).resolve().parent
    workbook = root / config.demand.workbook_path
    profiles = load_workbook_profiles(workbook)
    s1 = config.stage1

    class Lanes:
        mainline, continuing, exit = s1.mainline_lanes, s1.continuing_lanes, s1.exit_lanes

    identity = workbook_identity(workbook, profiles)
    capacity, cap, cap_speed = capacity_table(profiles, TrafficParameters(), Lanes)
    timings, profile = profile_simulation(config, profiles, s1.profile_top_functions)

    args.output.mkdir(parents=True, exist_ok=False)
    identity.to_csv(args.output / "workbook_identity.csv", index=False)
    capacity.to_csv(args.output / "capacity_vs_demand.csv", index=False)
    profile.to_csv(args.output / "profile.csv", index=False)
    plot_capacity(capacity, cap, args.output / "capacity_vs_demand.png", Lanes)
    print(f"IDM lane capacity: {cap:.0f} veh/h at {cap_speed * KMH_PER_MPS:.1f} km/h")
    print(f"Runtime for {s1.profile_duration_s:g} s: {timings}")
    print(f"Saved checks to {args.output}")


if __name__ == "__main__":
    main()
