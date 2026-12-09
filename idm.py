import numpy as np


def find_leader(vehicle, active_vehicles, lane_index=None):
    if lane_index is not None:
        return lane_index.find_leader(vehicle, idm_acceleration)

    from lane_changing import occupied_lanes

    leaders = {lane: None for lane in occupied_lanes(vehicle)}

    for other in active_vehicles:
        if other.x <= vehicle.x:
            continue

        for lane in occupied_lanes(other):
            if lane not in leaders:
                continue
            if leaders[lane] is None or other.x < leaders[lane].x:
                leaders[lane] = other

    return min(
        (leader for leader in leaders.values() if leader is not None),
        key=lambda leader: idm_acceleration(vehicle, leader),
        default=None
    )


def desired_gap(vehicle, leader):
    v = vehicle.v
    T = vehicle.time_headway
    a = vehicle.max_acceleration
    b = vehicle.comfortable_deceleration
    s0 = vehicle.min_gap

    delta_v = v - leader.v

    return s0 + max(
        0, v * T + v * delta_v / (2 * np.sqrt(a * b))
    )


def idm_acceleration(vehicle, leader):
    v = vehicle.v
    v0 = vehicle.desired_speed
    a = vehicle.max_acceleration

    free_road_term = (v / v0) ** 4

    if leader is None:
        return a * (1 - free_road_term)

    gap = max(leader.x - vehicle.x - leader.length, 0.1)

    interaction_term = (desired_gap(vehicle, leader) / gap) ** 2

    return a * (1 - free_road_term - interaction_term)


