import argparse
import math
from pathlib import Path

from matplotlib.animation import PillowWriter

from config import ScenarioConfig, SeedTree
from demand import load_workbook_profiles, profile_rates
from models import Highway, TrafficParameters
from simulation import simulate
from visualization import animate_simulation


def select_frames(frames, start, end, interval):
    """Sample frames at a consistent simulated-time interval."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("frame interval must be finite and positive")
    selected = []
    next_time = start
    for frame in frames:
        if frame[0] > end:
            break
        if frame[0] >= next_time:
            selected.append(frame)
            next_time = frame[0] + interval
    return selected


def main():
    config = ScenarioConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/simulation_gifs"))
    parser.add_argument("--hours", type=int, nargs="+", default=config.human_validation.hours)
    parser.add_argument("--duration", type=float, default=config.animation.duration_s)
    parser.add_argument("--clip-start", type=float, default=config.animation.clip_start_s)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    if (not args.hours or len(set(args.hours)) != len(args.hours)
            or any(not 0 <= hour < 24 for hour in args.hours)):
        parser.error("hours must be distinct integers from 0 to 23")
    if (not math.isfinite(args.duration) or not math.isfinite(args.clip_start)
            or not 0 <= args.clip_start < args.duration <= 3600):
        parser.error("require 0 <= clip-start < duration <= 3600 seconds")
    animation = config.animation
    if (not math.isfinite(animation.frame_interval_s) or animation.frame_interval_s <= 0
            or animation.fps < 1 or animation.dpi < 1):
        parser.error("animation frame interval, fps and dpi must be positive")

    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    seed = int(SeedTree(config.root_seed).rng(0, "simulation").integers(0, 2**63))
    args.output.mkdir(parents=True, exist_ok=False)
    for hour in args.hours:
        print(f"Simulating and rendering {hour:02}:00...", flush=True)
        road = Highway()
        mainline_rate, ramp_rate = profile_rates(profiles, hour, 1)
        result = simulate(
            road, TrafficParameters(), duration=args.duration,
            dt=config.human_validation.dt_s, seed=seed, record_frames=True,
            highway_rate=mainline_rate, ramp_rate=ramp_rate,
        )
        clip = select_frames(
            result["frames"], args.clip_start, args.duration, animation.frame_interval_s
        )
        if len(clip) < 2:
            raise ValueError("the requested clip contains fewer than two recorded frames")
        sampled = {**result, "frames": clip}
        rendered = animate_simulation(
            road, sampled, start_time=args.clip_start, end_time=args.duration,
            scenario_label=f"{hour:02}:00 weekday demand (human-only)",
        )
        path = args.output / f"traffic_{hour:02}00.gif"
        rendered.save(path, writer=PillowWriter(fps=animation.fps), dpi=animation.dpi)
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
