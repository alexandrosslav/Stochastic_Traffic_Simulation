from math import sqrt
from models import DrivingParameters, Vehicle
from lane_changing import occupies_lane
from idm import desired_gap, idm_acceleration
from config import SeedTree
from levy import sample_phantom_events, validate_phantom


def assign_av_types(vehicles, av, seed):
    """Assign paired AV marks and AV headways without consuming the traffic RNG."""
    import numpy as np

    if not np.isfinite(av.share) or not 0 <= av.share <= 1:
        raise ValueError("AV share must be finite and between 0 and 1")
    values = (av.time_headway_s, av.headway_half_range_s, av.max_acceleration_mps2,
              av.comfortable_deceleration_mps2, av.noise_sigma)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("AV parameters must be finite")
    if (av.headway_half_range_s < 0 or av.time_headway_s <= av.headway_half_range_s
            or av.max_acceleration_mps2 <= 0 or av.comfortable_deceleration_mps2 <= 0
            or av.noise_sigma < 0):
        raise ValueError("invalid AV headway, acceleration, deceleration or noise")
    if av.share == 0:
        return
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("AV scenarios require an integer simulation seed")
    tree = SeedTree(int(seed))
    type_rng = tree.rng(0, "vehicle_type")
    headway_rng = tree.rng(0, "vehicle_attributes")
    for vehicle in vehicles:
        mark = type_rng.random()
        headway = headway_rng.uniform(
            av.time_headway_s - av.headway_half_range_s,
            av.time_headway_s + av.headway_half_range_s,
        )
        if mark < av.share:
            vehicle.vehicle_type = "av"
            vehicle.time_headway = headway
            vehicle.max_acceleration = av.max_acceleration_mps2
            vehicle.comfortable_deceleration = av.comfortable_deceleration_mps2
            vehicle.driver_noise_sigma = av.noise_sigma

def assign_phantom_events(vehicles, phantom, seed):
    """Give each AV a compound-Poisson phantom-braking schedule (on-road time).

    Every vehicle consumes its own child stream keyed by its id, whether or not it
    is an AV, so schedules stay paired across AV shares for identical arrivals.
    """
    import numpy as np

    validate_phantom(phantom)
    if phantom.rate_per_av_hour == 0:
        return
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("phantom braking requires an integer simulation seed")
    tree = SeedTree(int(seed))
    for vehicle in vehicles:
        events = sample_phantom_events(tree.child_rng(0, "levy_phantom", vehicle.id), phantom)
        if vehicle.vehicle_type == "av":
            vehicle.phantom_events = events


def generate_arrival_times(rate, duration, rng):
    arrivals = []
    t = 0.0

    while True:
        t += rng.exponential(scale=1 / rate)

        if t >= duration:
            break

        arrivals.append(t)

    return arrivals

def generate_vehicles(highway, traffic, highway_arrivals, ramp_arrivals, rng, p=None):
    if p is None:
        p = DrivingParameters()

    vehicles = []

    for t in highway_arrivals:
        route = (
            "exiting"
            if rng.random() < traffic.exit_probability
            else "through"
        )

        vehicle = Vehicle(
            id=len(vehicles),
            x=highway.start,
            v=traffic.highway_entry_speed,
            lane=int(rng.integers(1, 4)),
            route=route,
            arrival_time=t,
            time_headway=p.time_headway,
            max_acceleration=p.max_acceleration,
            comfortable_deceleration=p.comfortable_deceleration,
        )

        vehicles.append(vehicle)

    for t in ramp_arrivals:
        vehicle = Vehicle(
            id=len(vehicles),
            x=highway.entrance,
            v=traffic.ramp_entry_speed,
            lane=0,
            route="entering",
            arrival_time=t,
            time_headway=p.time_headway,
            max_acceleration=p.max_acceleration,
            comfortable_deceleration=p.comfortable_deceleration,
        )

        vehicles.append(vehicle)

    if p is not None and p.heterogeneous_drivers:
        for vehicle in vehicles:
            vehicle.desired_speed = rng.uniform(80, 120) / 3.6
            vehicle.max_acceleration = rng.uniform(0.8, 2.2)
            vehicle.comfortable_deceleration = rng.uniform(1.5, 3.0)
            vehicle.time_headway = rng.uniform(0.7, 1.7)

    if p is not None and p.stochastic_lane_changes:
        for vehicle in vehicles:
            vehicle.lane_change_duration = rng.uniform(2.0, 4.0)

    vehicles.sort(key=lambda vehicle: vehicle.arrival_time)

    return vehicles


def fixed_speed_entry(vehicle, active_vehicles, traffic):
    """Admit a mainline vehicle at its nominal speed if the gap permits."""
    leader = min(
        (
            other for other in active_vehicles
            if occupies_lane(other, vehicle.lane)
        ),
        key=lambda other: other.x,
        default=None
    )

    if leader is None:
        return vehicle.v

    gap = leader.x - vehicle.x - leader.length

    if gap < max(traffic.highway_entry_min_gap, vehicle.min_gap):
        return None

    if idm_acceleration(vehicle, leader) < -vehicle.comfortable_deceleration:
        return None

    return vehicle.v


def can_enter(vehicle, active_vehicles, traffic=None):
    if (
        traffic is not None
        and traffic.fixed_highway_entry
        and vehicle.route != "entering"
    ):
        return fixed_speed_entry(vehicle, active_vehicles, traffic)

    # Original adaptive entry mechanism
    entry_speed = vehicle.v
    k = 2 * sqrt(vehicle.max_acceleration * vehicle.comfortable_deceleration)

    for other in active_vehicles:
        if not occupies_lane(other, vehicle.lane):
            continue

        gap = other.x - vehicle.x - other.length

        if gap < vehicle.min_gap:
            return None

        c = k * vehicle.time_headway - other.v
        max_speed = (-c + sqrt(c**2 + 4 * k * (gap - vehicle.min_gap))) / 2
        entry_speed = min(entry_speed, max_speed)

    return entry_speed


def process_arrivals(t, pending_vehicles, waiting_queues):
    while pending_vehicles:
        vehicle = pending_vehicles[0]

        if vehicle.arrival_time > t:
            break

        pending_vehicles.popleft()
        waiting_queues[vehicle.lane].append(vehicle)


def insert_upstream(vehicle, active_vehicles, traffic):
    """Insert immediately, moving the insertion point upstream as needed."""
    vehicle.v = min(vehicle.v, vehicle.desired_speed)
    leader = min(
        (other for other in active_vehicles
         if occupies_lane(other, vehicle.lane)),
        key=lambda other: other.x,
        default=None
    )
    if leader is not None:
        denominator = (
            1.0 - (vehicle.v / vehicle.desired_speed) ** 4
            + vehicle.comfortable_deceleration / vehicle.max_acceleration
        )
        braking_gap = desired_gap(vehicle, leader) / sqrt(denominator)
        minimum_gap = (
            vehicle.min_gap if vehicle.route == "entering"
            else max(vehicle.min_gap, traffic.highway_entry_min_gap)
        )
        gap = max(minimum_gap, braking_gap)
        vehicle.x = min(vehicle.x, leader.x - leader.length - gap)

    active_vehicles.append(vehicle)


def admit_vehicles(waiting_queues, active_vehicles, traffic=None, t=None, meter=None):
    if traffic is not None and traffic.physical_upstream_queue:
        for queue in waiting_queues.values():
            while queue:
                insert_upstream(queue.popleft(), active_vehicles, traffic)
        return

    metered = (
        traffic is not None and traffic.ramp_meter_veh_per_h is not None
        and t is not None and meter is not None
    )
    for lane, queue in waiting_queues.items():
        if not queue:
            continue
        if metered and lane == 0 and t - meter["last"] < 3600.0 / traffic.ramp_meter_veh_per_h:
            continue

        vehicle = queue[0]

        entry_speed = can_enter(vehicle, active_vehicles, traffic)

        if entry_speed is not None:
            vehicle.v = entry_speed
            active_vehicles.append(queue.popleft())
            if metered and lane == 0:
                meter["last"] = t



def process_departures(active_vehicles, completed_vehicles, highway):
    remaining = []
    for vehicle in active_vehicles:
        if vehicle.x >= highway.exit:
            if vehicle.route == 'entering' and vehicle.lane < 2:
                vehicle.failed_merge = True
            elif vehicle.route == 'exiting' and vehicle.lane >= 2:
                vehicle.missed_exit = True
        if vehicle.x >= highway.end:
            vehicle.completed = True
        if vehicle.completed:
            completed_vehicles.append(vehicle)
        else:
            remaining.append(vehicle)
    active_vehicles[:] = remaining



