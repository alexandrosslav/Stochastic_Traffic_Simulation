import numpy as np
from dataclasses import replace

from idm import desired_gap



def lane_neighbors(vehicle, target_lane, active_vehicles):
    """Find the closest leader and follower in the target lane."""
    leader = follower = None
    for other in active_vehicles:
        if other.id == vehicle.id or target_lane not in occupied_lanes(other):
            continue
        if other.x >= vehicle.x:
            if leader is None or other.x < leader.x:
                leader = other
        elif follower is None or other.x > follower.x:
            follower = other
    return (leader, follower)


def required_merge_gap(follower, leader, p):
    """Minimum gap implied by the allowed IDM braking threshold; use the original desired gap when relaxed acceptance is disabled."""
    s = desired_gap(follower, leader)
    if not p.relaxed_gap_acceptance:
        return s
    denominator = 1 - (follower.v / follower.desired_speed) ** 4 + p.safe_deceleration / follower.max_acceleration
    if denominator <= 0:
        return float('inf')
    return max(follower.min_gap, s / np.sqrt(denominator))


def merge_margin(vehicle, leader, follower, p):
    """Smallest clearance margin in metres, relative to the required front and rear gaps. Negative means the manoeuvre is rejected."""
    margin = float('inf')
    for rear, front in [(vehicle, leader), (follower, vehicle)]:
        if rear is None or front is None:
            continue
        gap = front.x - rear.x - front.length
        margin = min(margin, gap - required_merge_gap(rear, front, p))
    return margin


def desired_lane(vehicle, highway):
    if vehicle.missed_exit:
        return vehicle.lane

    if vehicle.route == "entering":
        if vehicle.lane == 0:
            return 1

    if vehicle.route == "exiting":
        if vehicle.lane == 2:
            return 1

        if vehicle.lane == 1:
            if highway.entrance <= vehicle.x < highway.exit:
                return 0

    return vehicle.lane


def get_lane_change_duration(vehicle, p):
    if vehicle.lane_change_duration is None:
        return p.lane_change_duration
    return vehicle.lane_change_duration


def can_change_lane(vehicle, target_lane, active_vehicles, highway, p):
    """Check adjacent-lane availability and the immediate neighbours in that lane."""
    if vehicle.target_lane is not None:
        return False
    if target_lane not in highway.available_lanes(vehicle.x) or abs(target_lane - vehicle.lane) != 1:
        return False
    if 0 in (vehicle.lane, target_lane):
        T = get_lane_change_duration(vehicle, p)
        distance = (vehicle.v + vehicle.max_acceleration * T) * T
        if vehicle.x + distance >= highway.exit:
            return False
    leader, follower = lane_neighbors(vehicle, target_lane, active_vehicles)
    return merge_margin(vehicle, leader, follower, p) >= 0


def seeking_merge(vehicle, highway, p):
    """True while a ramp driver is still actively looking for a gap, before the final decision zone."""
    return vehicle.route == 'entering' and vehicle.lane == 0 and vehicle.target_lane is None and (highway.exit - vehicle.x > p.merge_abandon_distance)


def merge_requests(active_vehicles, highway, p):
    """Assign each active ramp driver a nearby target-lane follower that could help create space."""
    requests = {}
    for ramp in active_vehicles:
        if not seeking_merge(ramp, highway, p):
            continue
        _, follower = lane_neighbors(ramp, 1, active_vehicles)
        if follower is not None and ramp.x - follower.x <= p.cooperation_distance:
            previous = requests.get(follower.id)
            if previous is None or ramp.x < previous.x:
                requests[follower.id] = ramp
    return requests


def change_lanes(active_vehicles, highway, p, t):
    """First process route-required changes; then courtesy changes and returns to lane 1."""
    ordered = sorted(active_vehicles, key=lambda v: v.x, reverse=True)
    for vehicle in ordered:
        if vehicle.target_lane is not None:
            continue
        target = desired_lane(vehicle, highway)
        if target != vehicle.lane and can_change_lane(vehicle, target, active_vehicles, highway, p):
            start_lane_change(vehicle, target, t)
    if not p.cooperative_lane_changes:
        return
    requests = merge_requests(active_vehicles, highway, p)
    for vehicle in ordered:
        if vehicle.target_lane is not None or vehicle.route != 'through' or t - vehicle.last_lane_change_time < p.lane_change_cooldown:
            continue
        if vehicle.lane == 1 and vehicle.id in requests:
            if can_change_lane(vehicle, 2, active_vehicles, highway, p):
                start_lane_change(vehicle, 2, t)
                vehicle.yielded_lane = True
        elif vehicle.lane == 2 and vehicle.yielded_lane:
            nearby = any((seeking_merge(ramp, highway, p) and abs(ramp.x - vehicle.x) <= p.cooperation_distance for ramp in active_vehicles))
            if not nearby and can_change_lane(vehicle, 1, active_vehicles, highway, p):
                start_lane_change(vehicle, 1, t)
                vehicle.yielded_lane = False


def merging_acceleration(vehicle, active_vehicles, highway, p, normal_a):
    """Evaluate candidate accelerations with a short constant-velocity prediction of the target lane. Never override normal IDM braking."""
    if not p.active_gap_seeking or not seeking_merge(vehicle, highway, p):
        return normal_a
    H = min(p.prediction_horizon, (highway.exit - p.merge_abandon_distance - vehicle.x) / max(vehicle.v + vehicle.max_acceleration * p.prediction_horizon, 1.0))
    if H < 0.5:
        return normal_a
    lower = min(0.0, max(-p.merge_deceleration, (p.merge_min_speed - vehicle.v) / H))
    if normal_a < lower:
        return normal_a
    upper = min(normal_a, vehicle.max_acceleration)
    projected = [replace(other, x=other.x + other.v * H) for other in active_vehicles if 1 in occupied_lanes(other)]
    candidates = np.linspace(lower, upper, 5)
    if lower <= 0 <= upper:
        candidates = np.append(candidates, 0.0)
    best_a = normal_a
    best_score = -float('inf')
    for a in candidates:
        probe = replace(vehicle, x=vehicle.x + vehicle.v * H + 0.5 * a * H ** 2, v=max(0.0, vehicle.v + a * H))
        leader, follower = lane_neighbors(probe, 1, projected)
        margin = merge_margin(probe, leader, follower, p)
        score = min(margin, 0.0) - abs(a - normal_a)
        if score > best_score:
            best_score = score
            best_a = a
    return best_a


def occupied_lanes(vehicle):
    if vehicle.target_lane is None:
        return [vehicle.lane]

    return [vehicle.lane, vehicle.target_lane]


def start_lane_change(vehicle, target_lane, t):
    vehicle.target_lane = target_lane
    vehicle.lane_change_start = t


def update_lane_changes(active_vehicles, p, t):
    for vehicle in active_vehicles:
        if vehicle.target_lane is None:
            continue

        if t - vehicle.lane_change_start >= get_lane_change_duration(vehicle, p):
            vehicle.lane = vehicle.target_lane
            vehicle.target_lane = None
            vehicle.lane_change_start = None
            vehicle.lane_changes += 1
            vehicle.last_lane_change_time = t


def lateral_position(vehicle, p, t):
    if vehicle.target_lane is None:
        return float(vehicle.lane)

    duration = get_lane_change_duration(vehicle, p)
    if duration <= 0:
        return float(vehicle.target_lane)

    progress = min(1.0, max(0.0, (t - vehicle.lane_change_start) / duration))
    fraction = (1 - np.cos(np.pi * progress)) / 2
    return vehicle.lane + (vehicle.target_lane - vehicle.lane) * fraction
