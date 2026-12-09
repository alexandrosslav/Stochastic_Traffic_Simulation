import numpy as np


def find_leader(vehicle, active_vehicles):
    leader = None

    for other in active_vehicles:
        if other.lane == vehicle.lane and other.x > vehicle.x:
            if leader is None or other.x < leader.x:
                leader = other

    return leader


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


