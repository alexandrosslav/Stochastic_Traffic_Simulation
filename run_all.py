"""Run the current workbook inspection, tests, and baseline simulation."""

from pathlib import Path
import sys
import unittest


def main():
    candidates = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)
    candidates.append(Path.cwd())
    workbook_name = Path("data") / "intensiteit-snelheid-export.xlsx"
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
    from models import Highway, TrafficParameters
    from simulation import simulate

    print("\n=== Workbook layout ===", flush=True)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        for name, frame in pd.read_excel(
            workbook, sheet_name=None, header=None
        ).items():
            print(f"=== sheet {name!r}: shape {frame.shape}")
            print(frame.head(40).to_string())

    print("\n=== Tests ===", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["test_demand", "test_mandatory_lane_changes"]
    )
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    if not result.wasSuccessful():
        raise SystemExit("Tests failed; baseline simulation was not run.")

    duration = 600.0  # ASSUMPTION: 10-minute baseline demonstration
    dt = 0.1  # ASSUMPTION: existing simulation time step, seconds
    seed = 42  # ASSUMPTION: fixed baseline seed
    print("\n=== Existing constant-demand baseline ===", flush=True)
    print("Running 10 simulated minutes; this may take a while.", flush=True)
    result = simulate(
        Highway(), TrafficParameters(), duration=duration, dt=dt,
        seed=seed, record_frames=False,
    )
    print(f"Generated vehicles: {len(result['vehicles'])}")
    print(f"Completed vehicles: {len(result['completed_vehicles'])}")
    print(f"Final waiting queue: {result['queue_lengths'][-1]} vehicles")
    speed = result["average_speed_mps"]
    if speed is None:
        print("Average speed: unavailable (no vehicle-time observed)")
    else:
        print(f"Average speed: {speed * 3.6:.1f} km/h")
    print("This is an uncalibrated baseline, not the completed Step 1 pipeline.")


if __name__ == "__main__":
    main()
