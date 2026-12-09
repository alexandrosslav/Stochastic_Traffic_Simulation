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

from idm import find_leader, idm_acceleration

from lane_changing import (
    change_lanes,
    merge_requests,
    merging_acceleration,
    occupied_lanes,
    lane_neighbors,
    update_lane_changes,
    lateral_position
)



def move_vehicles(active_vehicles, dt, highway, p, rng=None):
    """Compute accelerations from the old state and move front-to-back, with the original numerical overlap safeguard. No virtual obstacle at the exit."""
    updates = []
    noise_scale = p.sigma * np.sqrt(dt)
    if noise_scale > 0 and rng is None:
        rng = np.random.default_rng()
    requests = merge_requests(active_vehicles, highway, p) if p.cooperative_braking else {}
    for vehicle in sorted(active_vehicles, key=lambda v: v.x, reverse=True):
        leader = find_leader(vehicle, active_vehicles)
        acceleration = idm_acceleration(vehicle, leader)
        acceleration = merging_acceleration(vehicle, active_vehicles, highway, p, acceleration)
        if vehicle.lane == 1 and vehicle.route == 'through' and (vehicle.id in requests):
            ramp = requests[vehicle.id]
            target = max(p.merge_min_speed, ramp.v - 2.0)
            if vehicle.v > target:
                yielding = max(-p.yield_deceleration, (target - vehicle.v) / 2.0)
                acceleration = min(acceleration, yielding)
        noise = noise_scale * rng.normal() if noise_scale > 0 else 0.0
        new_v = max(0.0, vehicle.v + acceleration * dt + noise)
        leaders = [
            lane_neighbors(vehicle, lane, active_vehicles)[0]
            for lane in occupied_lanes(vehicle)
        ]
        updates.append((vehicle, leaders, new_v))
    for vehicle, leaders, new_v in updates:
        new_x = vehicle.x + new_v * dt
        max_x = min(
            (leader.x - leader.length - 0.1 for leader in leaders if leader is not None),
            default=float("inf")
        )
        if p.sigma > 0 and vehicle.target_lane is not None and 0 in occupied_lanes(vehicle):
            max_x = min(max_x, np.nextafter(highway.exit, -np.inf))
        new_x = max(vehicle.x, min(new_x, max_x))
        vehicle.v = (new_x - vehicle.x) / dt
        vehicle.x = new_x


def simulate(highway, traffic, duration=600.0,
             dt=0.1, seed=42, p=None):

    if p is None:
        p = DrivingParameters()

    if not np.isfinite(p.sigma) or p.sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")

    rng = np.random.default_rng(seed)

    # Generate arrivals
    highway_arrivals = generate_arrival_times(
        traffic.highway_arrival_rate, duration, rng
    )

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
        2: deque()
    }

    active_vehicles = []
    completed_vehicles = []

    # Store statistics
    times = [0.0]
    active_counts = [0]
    queue_lengths = [0]

    # Store animation frames
    frames = [(0.0, [], 0)]

    t = 0.0

    # Main simulation loop
    for step in range(1, int(np.ceil(duration / dt)) + 1):

        next_t = min(step * dt, duration)

        # Perform lane changes
        change_lanes(active_vehicles, highway, p, t)

        # Update positions and velocities
        move_vehicles(
            active_vehicles, next_t - t, highway, p, rng
        )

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
            waiting_queues, active_vehicles
        )

        # Record statistics
        times.append(t)
        active_counts.append(len(active_vehicles))

        queue_lengths.append(
            sum(len(q) for q in waiting_queues.values())
        )

        # Record animation snapshots
        if step % 5 == 0:
            frames.append((
                t,
                [
                    (v.x, lateral_position(v, p, t), v.route, v.length)
                    for v in active_vehicles
                ],
                queue_lengths[-1]
            ))

    return {
        "vehicles": vehicles,
        "active_vehicles": active_vehicles,
        "completed_vehicles": completed_vehicles,
        "waiting_queues": waiting_queues,
        "pending_vehicles": pending_vehicles,
        "times": times,
        "active_counts": active_counts,
        "queue_lengths": queue_lengths,
        "frames": frames
    }

