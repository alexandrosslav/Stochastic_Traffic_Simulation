from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import Manager
import os
from queue import Empty
from typing import Callable

import numpy as np

from simulation import simulate


@dataclass(frozen=True)
class ReplicationSummary:
    seed: int
    generated_vehicles: int
    completed_vehicles: int
    average_throughput_vehicles_per_hour: float | None
    average_speed_kmh: float | None
    failed_merges: int
    missed_exits: int
    lane_changes: int
    mean_active_vehicles: float
    mean_queue_length: float
    max_queue_length: int
    desired_direction_exit_ratio: float | None


def _run_replication(
    task,
    progress_callback=None,
    progress_queue=None,
    run_index=None
):
    highway, traffic, driving, duration, dt, seed, av_config = task

    if progress_queue is not None:
        def report_progress(completed_steps, total_steps):
            progress_queue.put(
                (run_index, completed_steps / total_steps)
            )
    else:
        report_progress = progress_callback

    results = simulate(
        highway,
        traffic,
        duration=duration,
        dt=dt,
        seed=seed,
        p=driving,
        record_frames=False,
        progress_callback=report_progress,
        av_config=av_config,
    )
    vehicles = results["vehicles"]
    completed_vehicles = results["completed_vehicles"]
    active_counts = results["active_counts"]
    queue_lengths = results["queue_lengths"]
    average_speed_mps = results["average_speed_mps"]

    return ReplicationSummary(
        seed=seed,
        generated_vehicles=len(vehicles),
        completed_vehicles=len(completed_vehicles),
        average_throughput_vehicles_per_hour=(
            len(completed_vehicles) * 3600 / duration
            if duration > 0
            else None
        ),
        average_speed_kmh=(
            average_speed_mps * 3.6
            if average_speed_mps is not None
            else None
        ),
        failed_merges=sum(vehicle.failed_merge for vehicle in vehicles),
        missed_exits=sum(vehicle.missed_exit for vehicle in vehicles),
        lane_changes=sum(vehicle.lane_changes for vehicle in vehicles),
        mean_active_vehicles=sum(active_counts) / len(active_counts),
        mean_queue_length=sum(queue_lengths) / len(queue_lengths),
        max_queue_length=max(queue_lengths, default=0),
        desired_direction_exit_ratio=(
            sum(not vehicle.failed_merge and not vehicle.missed_exit for vehicle in completed_vehicles)
            / len(completed_vehicles)
            if completed_vehicles
            else None
        ),
    )


def run_replications(
    highway,
    traffic,
    n_runs=1000,
    base_seed=42,
    duration=3600.0,
    dt=0.1,
    driving=None,
    max_workers=None,
    progress_callback: Callable[[int, int], None] | None = None,
    run_progress_callback: Callable[[int, float, bool], None] | None = None,
    av_config=None,
):
    """Run independent simulations and return one compact summary per seed."""
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1")
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    workers = max_workers
    if workers is None:
        workers = max(1, (os.cpu_count() or 1) - 1)
    workers = min(workers, n_runs)

    seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(base_seed).spawn(n_runs)
    ]
    tasks = [
        (highway, traffic, driving, duration, dt, seed, av_config)
        for seed in seeds
    ]

    if workers == 1:
        summaries = []
        for index, task in enumerate(tasks):
            def report_progress(completed_steps, total_steps):
                if run_progress_callback is not None:
                    run_progress_callback(
                        index + 1, completed_steps / total_steps, False
                    )

            summaries.append(_run_replication(
                task,
                progress_callback=(
                    report_progress if run_progress_callback is not None else None
                )
            ))
            if run_progress_callback is not None:
                run_progress_callback(index + 1, 1.0, True)
            if progress_callback is not None:
                progress_callback(index + 1, n_runs)
        return summaries

    summaries: dict[int, ReplicationSummary] = {}
    if run_progress_callback is None:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_run_replication, task): index
                for index, task in enumerate(tasks)
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                summaries[futures[future]] = future.result()
                if progress_callback is not None:
                    progress_callback(completed, n_runs)
    else:
        with Manager() as manager:
            progress_queue = manager.Queue()
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _run_replication, task, None, progress_queue, index
                    ): index
                    for index, task in enumerate(tasks)
                }
                pending = set(futures)
                finished_indices = set()
                completed = 0
                while pending:
                    try:
                        run_index, fraction = progress_queue.get(timeout=0.1)
                    except Empty:
                        pass
                    else:
                        if run_index not in finished_indices:
                            run_progress_callback(
                                run_index + 1, fraction, False
                            )

                    done = [future for future in pending if future.done()]
                    for future in done:
                        run_index = futures[future]
                        summaries[run_index] = future.result()
                        pending.remove(future)
                        finished_indices.add(run_index)
                        run_progress_callback(run_index + 1, 1.0, True)
                        completed += 1
                        if progress_callback is not None:
                            progress_callback(completed, n_runs)

    return [summaries[index] for index in range(n_runs)]
