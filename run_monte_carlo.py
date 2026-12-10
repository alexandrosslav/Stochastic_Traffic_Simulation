import argparse
from dataclasses import asdict
import csv
import math
import os
from pathlib import Path
import sys
import time

from models import DrivingParameters, Highway, TrafficParameters
from monte_carlo import run_replications
from config import AVConfig


def main():
    parser = argparse.ArgumentParser(description="Run stochastic traffic replications.")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--duration", type=float, default=3600.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("monte_carlo_results.csv"))
    parser.add_argument("--av-share", type=float, default=AVConfig().share,
                        help="assumed fraction of autonomous vehicles (0 to 1)")
    args = parser.parse_args()
    if not math.isfinite(args.av_share) or not 0 <= args.av_share <= 1:
        parser.error("--av-share must be between 0 and 1")

    highway = Highway(
        weaving_length=900.0,
        upstream_length=500.0,
        downstream_length=500.0
    )
    traffic = TrafficParameters(exit_probability=0.2)

    started = time.perf_counter()
    worker_count = (
        args.workers
        if args.workers is not None
        else max(1, (os.cpu_count() or 1) - 1)
    )
    worker_count = min(worker_count, max(1, args.runs))
    active_runs = {}
    displayed_lines = 0
    completed_runs = 0
    terminal_output = sys.stdout.isatty()

    def format_duration(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02}"

    def render_progress(total):
        nonlocal displayed_lines
        elapsed = time.perf_counter() - started
        work_done = min(
            total,
            completed_runs + sum(active_runs.values())
        )
        if work_done:
            eta = format_duration(elapsed * (total - work_done) / work_done)
        else:
            eta = "calculating..."

        width = 30
        filled = width * completed_runs // total
        overall_bar = "\u2588" * filled + "\u2591" * (width - filled)
        lines = [
            f"Overall: |{overall_bar}| {completed_runs}/{total} "
            f"({100 * completed_runs / total:5.1f}%)  ETA {eta}"
        ]
        for run_index, fraction in sorted(active_runs.items())[:worker_count]:
            run_filled = round(width * fraction)
            run_bar = "\u2588" * run_filled + "\u2591" * (width - run_filled)
            lines.append(
                f"Run {run_index:>4}: |{run_bar}| {100 * fraction:5.1f}%"
            )
        while len(lines) < worker_count + 1:
            lines.append("Waiting for a replication to start...")

        if terminal_output:
            if displayed_lines:
                sys.stdout.write(f"\033[{displayed_lines}A")
            for line in lines:
                sys.stdout.write(f"\r\033[2K{line}\n")
            sys.stdout.flush()
            displayed_lines = len(lines)

    def show_progress(completed, total):
        nonlocal completed_runs
        completed_runs = completed
        if terminal_output:
            render_progress(total)
        else:
            elapsed = time.perf_counter() - started
            work_done = min(
                total,
                completed_runs + sum(active_runs.values())
            )
            eta = (
                format_duration(elapsed * (total - work_done) / work_done)
                if work_done else "calculating..."
            )
            print(f"Completed {completed}/{total} replications; ETA {eta}")

    def show_run_progress(run_index, fraction, finished):
        if finished:
            active_runs.pop(run_index, None)
        else:
            active_runs[run_index] = fraction
        if terminal_output:
            render_progress(args.runs)

    if terminal_output and args.runs > 0:
        render_progress(args.runs)

    summaries = run_replications(
        highway,
        traffic,
        n_runs=args.runs,
        base_seed=args.seed,
        duration=args.duration,
        dt=args.dt,
        driving=DrivingParameters(),
        max_workers=worker_count,
        progress_callback=show_progress,
        run_progress_callback=show_run_progress,
        av_config=AVConfig(share=args.av_share),
    )

    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=asdict(summaries[0]).keys())
        writer.writeheader()
        writer.writerows(asdict(summary) for summary in summaries)

    print(f"Wrote {len(summaries)} summaries to {args.output}")
    print(f"Elapsed: {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
