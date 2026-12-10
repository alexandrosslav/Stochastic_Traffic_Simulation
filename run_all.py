"""Run the current workbook inspection, tests, and baseline simulation."""

import argparse
import math
from pathlib import Path
import sys
import unittest


def main():
    from config import ScenarioConfig

    config = ScenarioConfig()
    demand = config.demand
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("constant", "profile"), default=demand.mode)
    parser.add_argument("--start-hour", type=int, default=demand.start_hour)
    parser.add_argument("--hours", type=int, default=demand.n_hours)
    parser.add_argument("--duration", type=float, default=None, help="simulation duration in seconds")
    parser.add_argument("--detector-x", type=float, default=config.measurements.detector_x_m,
                        help="detector position in metres")
    parser.add_argument("--av-share", type=float, default=config.av.share,
                        help="assumed fraction of autonomous vehicles (0 to 1)")
    args = parser.parse_args()
    if not 0 <= args.start_hour < 24 or args.hours < 1:
        parser.error("--start-hour must be 0..23 and --hours must be positive")
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
        or (args.mode == "profile" and args.duration > args.hours * 3600)
    ):
        parser.error("--duration must be positive and fit within the selected profile")
    if not math.isfinite(args.av_share) or not 0 <= args.av_share <= 1:
        parser.error("--av-share must be between 0 and 1")
    config.av.share = args.av_share

    candidates = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)
    candidates.append(Path.cwd())
    workbook_name = Path(demand.workbook_path)
    root = next(
        (path for path in candidates if (path / workbook_name).is_file()),
        None,
    )
    if root is None:
        searched = "\n".join(f"  {path / workbook_name}" for path in candidates)
        raise FileNotFoundError(
            "The Python kernel cannot access the project workbook. Searched:\n"
            f"{searched}\n"
            "Open a local copy of the repository in VS Code and run this file "
            "there; a GitHub virtual workspace is not a local filesystem."
        )
    workbook = root / workbook_name

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import pandas as pd
    from demand import (
        MAINLINE_DETECTOR, RAMP_DETECTOR, load_workbook_profiles, profile_rates,
    )
    from models import Highway, TrafficParameters
    from simulation import simulate
    from visualization import save_detector_plot

    print("\n=== Workbook layout ===", flush=True)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        for name, frame in pd.read_excel(
            workbook, sheet_name=None, header=None
        ).items():
            print(f"=== sheet {name!r}: shape {frame.shape}")
            print(frame.head(40).to_string())

    print("\n=== Tests ===", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["test_demand", "test_measurements", "test_autonomous_vehicles",
         "test_mandatory_lane_changes"]
    )
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    if not result.wasSuccessful():
        raise SystemExit("Tests failed; baseline simulation was not run.")

    profiles = load_workbook_profiles(workbook)
    print("\n=== Detector profiles ===", flush=True)
    print(f"Assumed mainline: {MAINLINE_DETECTOR}; assumed ramp: {RAMP_DETECTOR}")
    rates = (None, None)
    if args.mode == "profile":
        rates = profile_rates(profiles, args.start_hour, args.hours)
        print(f"Weekday profile: {args.start_hour:02}:00, {args.hours} hour(s)")

    duration = args.duration
    if duration is None:
        # ASSUMPTION: 10-minute baseline demonstration in constant mode.
        duration = args.hours * 3600.0 if args.mode == "profile" else 600.0
    dt = 0.1  # ASSUMPTION: existing simulation time step, seconds
    seed = 42  # ASSUMPTION: fixed baseline seed
    print(f"\n=== {args.mode.capitalize()}-demand baseline ===", flush=True)
    print(f"Running {duration:g} simulated seconds; this may take a while.", flush=True)
    config.measurements.detector_x_m = args.detector_x
    result = simulate(
        Highway(), TrafficParameters(), duration=duration, dt=dt,
        seed=seed, record_frames=False, highway_rate=rates[0], ramp_rate=rates[1],
        measurement_config=config.measurements, av_config=config.av,
    )
    print(f"Generated vehicles: {len(result['vehicles'])}")
    if args.av_share:
        print(f"Generated AVs: {sum(v.vehicle_type == 'av' for v in result['vehicles'])}")
    print(f"Completed vehicles: {len(result['completed_vehicles'])}")
    print(f"Final waiting queue: {result['queue_lengths'][-1]} vehicles")
    speed = result["average_speed_mps"]
    if speed is None:
        print("Average speed: unavailable (no vehicle-time observed)")
    else:
        print(f"Average speed: {speed * 3.6:.1f} km/h")
    measurements = result["measurements"]
    print(f"Detector breakdown observed: {measurements['breakdown_observed']}")
    print(f"Unfinished trips (right-censored): {len(measurements['unfinished_travel_time_lower_bounds_s'])}")
    for threshold, rate in measurements["near_miss_events_per_1000_admitted"].items():
        print(f"TTC <= {threshold:g} s events per 1,000 admitted vehicles: {rate}")
        if args.av_share:
            print(f"  Follower/leader types: {measurements['near_miss_events_by_vehicle_type'][threshold]}")
    print(f"Hard-braking events: {measurements['hard_braking_events']}")
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    output = figures / "detector_metrics.png"
    save_detector_plot(measurements, output)
    print(f"Saved detector figure: {output}")
    print("This is an uncalibrated baseline, not the completed Step 1 pipeline.")


if __name__ == "__main__":
    main()
