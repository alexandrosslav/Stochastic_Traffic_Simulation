"""GIFs of the final pipeline scenario: calibrated human parameters, assumed AVs and phantom braking."""
import argparse
from pathlib import Path

from matplotlib.animation import PillowWriter

import pipeline
from config import AVConfig, PhantomBrakingConfig, ScenarioConfig, SeedTree
from demand import profile_rates
from models import DrivingParameters, Highway, TrafficParameters
from optimize import load_theta
from render_simulation_gifs import select_frames
from simulation import simulate
from visualization import animate_simulation

CLIP_START_S = 360.0  # ASSUMPTION: final minute of the 420 s pipeline horizon


def main():
    cfg = ScenarioConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4", default="figures/final_quick/stage4")
    parser.add_argument("--output", type=Path, default=Path("figures/final_gifs"))
    parser.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    args.output.mkdir(parents=True)
    theta = load_theta(args.stage4)
    pc, ani = cfg.pipeline, cfg.animation
    mainline, ramp = profile_rates(
        pipeline.load_workbook_profiles(cfg.demand.workbook_path), pc.hour, 1)
    seed = int(SeedTree(cfg.root_seed).rng(0, "simulation").integers(0, 2**63))
    for share in args.shares:
        road = Highway()
        result = simulate(
            road, TrafficParameters(), duration=pc.duration_s, dt=pc.dt_s, seed=seed,
            p=DrivingParameters(sigma=theta.get("human_sigma", pc.human_sigma)),
            record_frames=True, highway_rate=mainline, ramp_rate=ramp,
            av_config=AVConfig(share=share),
            phantom_config=PhantomBrakingConfig(rate_per_av_hour=pc.phantom_rate_per_av_hour),
            human_attrs={
                "desired_speed": theta.get("human_v0_kmh", pc.human_v0_kmh) / 3.6,
                "time_headway": theta.get("human_time_headway_s", pc.human_time_headway_s),
                "max_acceleration": theta.get("human_max_acceleration", pc.human_max_acceleration),
                "comfortable_deceleration": theta.get(
                    "human_comfortable_deceleration", pc.human_comfortable_deceleration),
            },
        )
        clip = select_frames(result["frames"], CLIP_START_S, pc.duration_s, ani.frame_interval_s)
        animation = animate_simulation(
            road, {**result, "frames": clip},
            scenario_label=f"{pc.hour:02}:00 | calibrated humans | AV share {share:.0%} (assumed AVs)")
        path = args.output / f"traffic_av_{int(share * 100):03d}.gif"
        animation.save(path, writer=PillowWriter(fps=ani.fps), dpi=ani.dpi)
        print(f"Saved {path} ({len(clip)} frames)", flush=True)


if __name__ == "__main__":
    main()
