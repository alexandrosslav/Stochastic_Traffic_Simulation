import numpy as np
from collections import deque

from models import DrivingParameters

from traffic import (
    generate_arrival_times,
    generate_vehicles,
    assign_av_types,
    assign_phantom_events,
    process_arrivals,
    admit_vehicles,
    process_departures
)

from demand import generate_arrival_times_nhpp
from idm import find_leader, idm_acceleration
from measurements import TrafficMeasurements
from levy import (
    make_blocker, phantom_deceleration, sample_incidents, validate_incidents,
)
from sde import ou_exact_update
from config import SeedTree
from lane_changing import occupies_lane

from lane_changing import (
    LaneIndex,
    change_lanes,
    desired_lane,
    merge_requests,
    merging_acceleration,
    update_lane_changes,
    lateral_position
)



def move_vehicles(active_vehicles, dt, highway, p, rng=None, noise_tree=None):
    """Compute stochastic velocity updates and move vehicles front-to-back.

    White noise: dv = a dt + sigma dW (Euler-Maruyama). OU noise: dv = (a + xi) dt with
    xi an exact-transition OU process. Phantom braking caps the acceleration at -depth
    while a pulse of the vehicle's schedule is active. Blockers do not move.
    """
    updates = []

    lane_index = LaneIndex(active_vehicles)

    root_dt = np.sqrt(dt)
    noise_scale = p.sigma * root_dt
    if rng is None and (noise_scale > 0 or any(
        v.driver_noise_sigma is not None and v.driver_noise_sigma > 0
        for v in active_vehicles
    )):
        rng = np.random.default_rng()

    requests = (
        merge_requests(active_vehicles, highway, p, lane_index)
        if p.cooperative_braking else {}
    )

    ou_noise = p.noise_model == "ou"

    for vehicle in sorted(active_vehicles, key=lambda v: v.x, reverse=True):
        if vehicle.blocker:
            continue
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

        if vehicle.phantom_events:
            depth = phantom_deceleration(vehicle.phantom_events, vehicle.on_road_time)
            if depth > 0:
                acceleration = min(acceleration, -depth)
            vehicle.on_road_time += dt

        vehicle_noise_scale = (
            noise_scale if vehicle.driver_noise_sigma is None
            else vehicle.driver_noise_sigma * root_dt
        )
        if ou_noise:
            stationary_std = (
                p.sigma if vehicle.driver_noise_sigma is None else vehicle.driver_noise_sigma
            )
            noise = 0.0
            if stationary_std > 0:
                if noise_tree is not None and vehicle.noise_rng is None:
                    vehicle.noise_rng = noise_tree.child_rng(0, "driver_noise", vehicle.id)
                source = vehicle.noise_rng if noise_tree is not None else rng
                z = source.normal()
                vehicle.noise_state = (
                    stationary_std * z if vehicle.noise_state is None
                    else float(ou_exact_update(
                        vehicle.noise_state, dt, 1.0 / p.ou_time_scale_s, stationary_std, z))
                )
                acceleration += vehicle.noise_state
        else:
            noise = (
                vehicle_noise_scale * rng.normal()
                if noise_scale > 0 or vehicle_noise_scale > 0 else 0.0
            )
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

        vehicle_sigma = p.sigma if vehicle.driver_noise_sigma is None else vehicle.driver_noise_sigma
        if vehicle_sigma > 0 and vehicle.target_lane is not None:
            max_x = min(max_x, np.nextafter(highway.exit, -np.inf))

        new_x = max(vehicle.x, min(new_x, max_x))

        vehicle.v = (new_x - vehicle.x) / dt
        vehicle.x = new_x

    return sum(vehicle.v for vehicle, _, _ in updates), len(updates)

def simulate(highway, traffic, duration=600.0,
             dt=0.1, seed=42, p=None, record_frames=True,
             progress_callback=None, highway_rate=None, ramp_rate=None,
             measurement_config=None, av_config=None,
             phantom_config=None, incident_config=None, human_attrs=None):
    """highway_rate / ramp_rate: optional PiecewiseConstantRate (time-varying
    arrivals via thinning). If None, the constant rates in `traffic` are used."""

    if p is None:
        p = DrivingParameters()

    if not np.isfinite(p.sigma) or p.sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if p.noise_model not in ("white", "ou"):
        raise ValueError("noise_model must be 'white' or 'ou'")
    if not np.isfinite(p.ou_time_scale_s) or p.ou_time_scale_s <= 0:
        raise ValueError("ou_time_scale_s must be finite and positive")

    measurements = (
        TrafficMeasurements(measurement_config, highway, duration)
        if measurement_config is not None else None
    )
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
    for attribute, value in (human_attrs or {}).items():
        for vehicle in vehicles:
            setattr(vehicle, attribute, value)
    if av_config is not None:
        assign_av_types(vehicles, av_config, seed)
    show_vehicle_types = av_config is not None and av_config.share > 0
    if phantom_config is not None:
        assign_phantom_events(vehicles, phantom_config, seed)
    incidents = []
    if incident_config is not None:
        validate_incidents(incident_config)
        if incident_config.rate_per_hour > 0:
            if not isinstance(seed, (int, np.integer)):
                raise ValueError("incidents require an integer simulation seed")
            incidents = sample_incidents(
                SeedTree(int(seed)).rng(0, "levy_incident"), incident_config, highway, duration
            )
    pending_incidents = list(enumerate(incidents))
    placed_incidents = {}
    blockers = {}
    noise_tree = (
        SeedTree(int(seed))
        if p.noise_model == "ou" and isinstance(seed, (int, np.integer)) else None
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
    meter = {"last": -float("inf")}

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

        # Lane-blocking incidents: remove expired blockers, place due ones once free.
        for index in [i for i, b in blockers.items() if incidents[i].end_s <= t]:
            active_vehicles.remove(blockers.pop(index))
        for index, incident in list(pending_incidents):
            if incident.end_s <= t:
                pending_incidents.remove((index, incident))
            elif incident.start_s <= t:
                blocker = make_blocker(incident, index)
                if not any(
                    occupies_lane(other, blocker.lane)
                    and abs(other.x - blocker.x) < blocker.length
                    for other in active_vehicles
                ):
                    active_vehicles.append(blocker)
                    blockers[index] = blocker
                    placed_incidents[index] = t
                    pending_incidents.remove((index, incident))

        # Perform lane changes
        change_lanes(active_vehicles, highway, p, t)

        # Update positions and velocities
        if measurements is not None:
            previous_positions = [v.x for v in active_vehicles]
            previous_speeds = [v.v for v in active_vehicles]
            measurements.record_queue(
                t, next_t, sum(len(queue) for queue in waiting_queues.values())
            )
        step_speed_sum, step_vehicle_count = move_vehicles(
            active_vehicles, next_t - t, highway, p, rng, noise_tree
        )
        if measurements is not None:
            measurements.record_movement(
                active_vehicles, previous_positions, t, next_t, highway.end
            )
            measurements.record_safety(
                active_vehicles, previous_speeds, next_t - t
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
            waiting_queues, active_vehicles, traffic, t, meter
        )

        # Record statistics
        times.append(t)
        active_counts.append(len(active_vehicles) - len(blockers))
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
            if show_vehicle_types:
                frame_vehicles = [
                    (*frame, False, vehicle.vehicle_type)
                    for frame, vehicle in zip(frame_vehicles, active_vehicles)
                ]
            ramp_queue_x = highway.entrance
            for vehicle in waiting_queues[0]:
                ramp_queue_x -= vehicle.length + vehicle.min_gap
                queued_frame = (
                    ramp_queue_x,
                    highway.ramp_lane_center(ramp_queue_x),
                    vehicle.route,
                    vehicle.length,
                    vehicle.width,
                    True
                )
                if show_vehicle_types:
                    queued_frame = (*queued_frame, vehicle.vehicle_type)
                frame_vehicles.append(queued_frame)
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
        "frames": frames,
        "incidents": [
            {"start_s": incident.start_s, "end_s": incident.end_s, "lane": incident.lane,
             "x": incident.x, "placed_at_s": placed_incidents.get(index)}
            for index, incident in enumerate(incidents)
        ],
        "measurements": (
            measurements.results(
                vehicles,
                len(vehicles) - len(pending_vehicles)
                - sum(len(queue) for queue in waiting_queues.values()),
            ) if measurements is not None else None
        )
    }

