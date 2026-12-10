import numpy as np
from collections import deque

from models import DrivingParameters

from traffic import (
    generate_arrival_times,
    generate_vehicles,
    process_arrivals,
    admit_vehicles,
    process_departures
)

from demand import generate_arrival_times_nhpp
from idm import find_leader, idm_acceleration

from lane_changing import (
    LaneIndex,
    change_lanes,
    desired_lane,
    merge_requests,
    merging_acceleration,
    update_lane_changes,
    lateral_position
)



def move_vehicles(active_vehicles, dt, highway, p, rng=None):
    """Compute stochastic velocity updates and move vehicles front-to-back."""
    updates = []

    lane_index = LaneIndex(active_vehicles)

    noise_scale = p.sigma * np.sqrt(dt)
    if noise_scale > 0 and rng is None:
        rng = np.random.default_rng()

    requests = (
        merge_requests(active_vehicles, highway, p, lane_index)
        if p.cooperative_braking else {}
    )

    for vehicle in sorted(active_vehicles, key=lambda v: v.x, reverse=True):
        leader = find_leader(vehicle, active_vehicles, lane_index)
        acceleration = idm_acceleration(vehicle, leader)

        acceleration = merging_acceleration(
            vehicle, active_vehicles, highway, p, acceleration, lane_index
        )

        requester = requests.get(vehicle.id)
        if (
            requester is not None
            and vehicle.route == "through"
            and vehicle.lane == desired_lane(requester, highway)
        ):
            target = max(p.merge_min_speed, requester.v - 2.0)

            if vehicle.v > target:
                yielding = max(-p.yield_deceleration, (target - vehicle.v) / 2.0)
                acceleration = min(acceleration, yielding)

        noise = noise_scale * rng.normal() if noise_scale > 0 else 0.0
        new_v = max(0.0, vehicle.v + acceleration * dt + noise)

        leaders = lane_index.leaders(vehicle)
        updates.append((vehicle, leaders, new_v))

    for vehicle, leaders, new_v in updates:
        new_x = vehicle.x + new_v * dt

        max_x = min(
            (leader.x - leader.length - 0.1
             for leader in leaders if leader is not None),
            default=float("inf")
        )

        if p.sigma > 0 and vehicle.target_lane is not None:
            max_x = min(max_x, np.nextafter(highway.exit, -np.inf))

        new_x = max(vehicle.x, min(new_x, max_x))

        vehicle.v = (new_x - vehicle.x) / dt
        vehicle.x = new_x

    return sum(vehicle.v for vehicle, _, _ in updates), len(updates)

def simulate(highway, traffic, duration=600.0,
             dt=0.1, seed=42, p=None, record_frames=True,
             progress_callback=None, highway_rate=None, ramp_rate=None):
    """highway_rate / ramp_rate: optional PiecewiseConstantRate (time-varying
    arrivals via thinning). If None, the constant rates in `traffic` are used."""

    if p is None:
        p = DrivingParameters()

    if not np.isfinite(p.sigma) or p.sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")

    rng = np.random.default_rng(seed)

    # Generate arrivals
    if highway_rate is not None:
        highway_arrivals = generate_arrival_times_nhpp(
            highway_rate, highway_rate.max_rate, duration, rng
        )
    else:
        highway_arrivals = generate_arrival_times(
            traffic.highway_arrival_rate, duration, rng
        )

    if ramp_rate is not None:
        ramp_arrivals = generate_arrival_times_nhpp(
            ramp_rate, ramp_rate.max_rate, duration, rng
        )
    else:
        ramp_arrivals = generate_arrival_times(
            traffic.ramp_arrival_rate, duration, rng
        )

    vehicles = generate_vehicles(
        highway, traffic, highway_arrivals, ramp_arrivals, rng, p
    )

    # Initialize vehicle collections
    pending_vehicles = deque(vehicles)

    waiting_queues = {
        0: deque(),
        1: deque(),
        2: deque(),
        3: deque()
    }

    active_vehicles = []
    completed_vehicles = []

    # Store statistics
    times = [0.0]
    active_counts = [0]
    upstream_counts = [0]
    queue_lengths = [0]
    speed_vehicle_seconds = 0.0
    observed_vehicle_seconds = 0.0

    # Store animation frames
    frames = [(0.0, [], 0)] if record_frames else []

    t = 0.0

    # Main simulation loop
    total_steps = int(np.ceil(duration / dt))
    progress_interval = max(1, total_steps // 50)
    for step in range(1, total_steps + 1):

        next_t = min(step * dt, duration)

        # Perform lane changes
        change_lanes(active_vehicles, highway, p, t)

        # Update positions and velocities
        step_speed_sum, step_vehicle_count = move_vehicles(
            active_vehicles, next_t - t, highway, p, rng
        )
        step_duration = next_t - t
        speed_vehicle_seconds += step_speed_sum * step_duration
        observed_vehicle_seconds += step_vehicle_count * step_duration

        update_lane_changes(active_vehicles, p, next_t)

        # Remove departing vehicles
        process_departures(
            active_vehicles, completed_vehicles, highway
        )

        # Advance time
        t = next_t

        # Process new arrivals
        process_arrivals(
            t, pending_vehicles, waiting_queues
        )

        # Admit waiting vehicles
        admit_vehicles(
            waiting_queues, active_vehicles, traffic
        )

        # Record statistics
        times.append(t)
        active_counts.append(len(active_vehicles))
        upstream_counts.append(sum(
            v.x < (highway.entrance if v.route == 'entering' else highway.start)
            for v in active_vehicles
        ) if traffic.physical_upstream_queue else 0)

        queue_lengths.append(
            sum(len(q) for q in waiting_queues.values())
        )

        # Record animation snapshots
        if record_frames and step % 5 == 0:
            frame_vehicles = [
                (
                    v.x,
                    lateral_position(v, p, t, highway),
                    v.route,
                    v.length,
                    v.width
                )
                for v in active_vehicles
            ]
            ramp_queue_x = highway.entrance
            for vehicle in waiting_queues[0]:
                ramp_queue_x -= vehicle.length + vehicle.min_gap
                frame_vehicles.append((
                    ramp_queue_x,
                    highway.ramp_lane_center(ramp_queue_x),
                    vehicle.route,
                    vehicle.length,
                    vehicle.width,
                    True
                ))
            frames.append((
                t,
                frame_vehicles,
                queue_lengths[-1]
            ))

        if progress_callback is not None and (
            step % progress_interval == 0 or step == total_steps
        ):
            progress_callback(step, total_steps)

    return {
        "vehicles": vehicles,
        "active_vehicles": active_vehicles,
        "completed_vehicles": completed_vehicles,
        "waiting_queues": waiting_queues,
        "pending_vehicles": pending_vehicles,
        "times": times,
        "active_counts": active_counts,
        "upstream_counts": upstream_counts,
        "physical_upstream_queue": traffic.physical_upstream_queue,
        "queue_lengths": queue_lengths,
        "average_speed_mps": (
            speed_vehicle_seconds / observed_vehicle_seconds
            if observed_vehicle_seconds
            else None
        ),
        "frames": frames
    }

