import numpy as np
from bisect import bisect_left, bisect_right
from idm import idm_acceleration


def occupies_lane(vehicle, lane):
    return vehicle.lane == lane or vehicle.target_lane == lane


class LaneIndex:
    """Sorted lane occupancy for fast front/rear vehicle lookups during a step."""

    def __init__(self, active_vehicles):
        vehicles_by_lane = {}
        self._order_by_id = {}
        for order, vehicle in enumerate(active_vehicles):
            self._order_by_id[vehicle.id] = order
            vehicles_by_lane.setdefault(vehicle.lane, []).append(vehicle)
            if vehicle.target_lane is not None and vehicle.target_lane != vehicle.lane:
                vehicles_by_lane.setdefault(vehicle.target_lane, []).append(vehicle)

        self._vehicles_by_lane = {}
        self._positions_by_lane = {}
        self._sort_keys_by_lane = {}
        for lane, vehicles in vehicles_by_lane.items():
            vehicles.sort(key=lambda vehicle: (vehicle.x, self._order_by_id[vehicle.id]))
            self._vehicles_by_lane[lane] = vehicles
            self._positions_by_lane[lane] = [vehicle.x for vehicle in vehicles]
            self._sort_keys_by_lane[lane] = [
                (vehicle.x, self._order_by_id[vehicle.id])
                for vehicle in vehicles
            ]

    def vehicles_in_lane(self, lane):
        return self._vehicles_by_lane.get(lane, ())

    def add_occupancy(self, vehicle, lane):
        vehicles = self._vehicles_by_lane.setdefault(lane, [])
        positions = self._positions_by_lane.setdefault(lane, [])
        sort_keys = self._sort_keys_by_lane.setdefault(lane, [])
        sort_key = (vehicle.x, self._order_by_id[vehicle.id])
        index = bisect_left(sort_keys, sort_key)
        if index < len(sort_keys) and sort_keys[index] == sort_key:
            return
        vehicles.insert(index, vehicle)
        positions.insert(index, vehicle.x)
        sort_keys.insert(index, sort_key)

    def neighbors(self, vehicle, target_lane):
        lane_vehicles = self._vehicles_by_lane.get(target_lane, ())
        positions = self._positions_by_lane.get(target_lane, ())
        split = bisect_left(positions, vehicle.x)

        leader = None
        for index in range(split, len(lane_vehicles)):
            candidate = lane_vehicles[index]
            if candidate.id != vehicle.id:
                leader = candidate
                break

        follower = None
        if split:
            follower_x = positions[split - 1]
            group_start = bisect_left(positions, follower_x, 0, split)
            for index in range(group_start, split):
                candidate = lane_vehicles[index]
                if candidate.id != vehicle.id:
                    follower = candidate
                    break

        return leader, follower

    def leaders(self, vehicle):
        leaders = []
        lanes = [vehicle.lane]
        if vehicle.target_lane is not None and vehicle.target_lane != vehicle.lane:
            lanes.append(vehicle.target_lane)
        for lane in lanes:
            leader, _ = self.neighbors(vehicle, lane)
            if leader is not None:
                leaders.append(leader)
        return leaders

    def find_leader(self, vehicle, acceleration):
        best_leader = None
        best_acceleration = float("inf")
        for lane_index, lane in enumerate((vehicle.lane, vehicle.target_lane)):
            if lane is None or (lane_index and lane == vehicle.lane):
                continue
            vehicles = self._vehicles_by_lane.get(lane, ())
            positions = self._positions_by_lane.get(lane, ())
            split = bisect_right(positions, vehicle.x)
            leader = None
            for index in range(split, len(vehicles)):
                if vehicles[index].id != vehicle.id:
                    leader = vehicles[index]
                    break
            if leader is None:
                continue
            candidate_acceleration = acceleration(vehicle, leader)
            if candidate_acceleration < best_acceleration:
                best_leader = leader
                best_acceleration = candidate_acceleration
        return best_leader



def lane_neighbors(vehicle, target_lane, active_vehicles):
    """Find the closest leader and follower in the target lane."""
    leader = follower = None
    for other in active_vehicles:
        if other.id == vehicle.id or not occupies_lane(other, target_lane):
            continue
        if other.x >= vehicle.x:
            if leader is None or other.x < leader.x:
                leader = other
        elif follower is None or other.x > follower.x:
            follower = other
    return (leader, follower)


def required_merge_gap(follower, leader, p):
    """Minimum gap implied by the allowed IDM braking threshold; use the original desired gap when relaxed acceptance is disabled."""
    return _required_gap(follower, follower.v, leader.v, p)


def _required_gap(follower, follower_speed, leader_speed, p):
    delta_v = follower_speed - leader_speed
    desired = follower.min_gap + max(
        0,
        follower_speed * follower.time_headway
        + follower_speed * delta_v
        / (2 * np.sqrt(follower.max_acceleration * follower.comfortable_deceleration))
    )
    if not p.relaxed_gap_acceptance:
        return desired
    denominator = (
        1 - (follower_speed / follower.desired_speed) ** 4
        + p.safe_deceleration / follower.max_acceleration
    )
    if denominator <= 0:
        return float('inf')
    return max(follower.min_gap, desired / np.sqrt(denominator))


def merge_margin(vehicle, leader, follower, p):
    """Smallest clearance margin in metres, relative to the required front and rear gaps. Negative means the manoeuvre is rejected."""
    margin = float('inf')
    for rear, front in [(vehicle, leader), (follower, vehicle)]:
        if rear is None or front is None:
            continue
        gap = front.x - rear.x - front.length
        margin = min(margin, gap - required_merge_gap(rear, front, p))
    return margin


def _projected_neighbors(projected_lane, projected_positions, vehicle_id, x):
    split = bisect_left(projected_positions, x)

    leader = leader_x = None
    for index in range(split, len(projected_lane)):
        candidate_x, candidate = projected_lane[index]
        if candidate.id != vehicle_id:
            leader_x, leader = candidate_x, candidate
            break

    follower = follower_x = None
    if split:
        follower_x = projected_positions[split - 1]
        group_start = bisect_left(projected_positions, follower_x, 0, split)
        for index in range(group_start, split):
            candidate_x, candidate = projected_lane[index]
            if candidate.id != vehicle_id:
                follower_x, follower = candidate_x, candidate
                break

    return leader, leader_x, follower, follower_x


def _projected_merge_margin(vehicle, probe_x, probe_v, leader, leader_x, follower, follower_x, p):
    margin = float('inf')
    if leader is not None:
        gap = leader_x - probe_x - leader.length
        margin = min(margin, gap - _required_gap(vehicle, probe_v, leader.v, p))
    if follower is not None:
        gap = probe_x - follower_x - vehicle.length
        margin = min(margin, gap - _required_gap(follower, follower.v, probe_v, p))
    return margin


def desired_lane(vehicle, highway):
    if vehicle.missed_exit:
        return vehicle.lane

    # No mandatory lane changes before the weaving section
    if vehicle.x < highway.entrance:
        return vehicle.lane

    if vehicle.route == "entering":
        if vehicle.lane == 0:
            return 1
        if vehicle.lane == 1:
            return 2

    if vehicle.route == "exiting":
        if vehicle.lane > 1:
            return vehicle.lane - 1

    if vehicle.route == "through" and vehicle.lane == 1:
        return 2

    return vehicle.lane

def get_lane_change_duration(vehicle, p):
    if vehicle.lane_change_duration is None:
        return p.lane_change_duration
    return vehicle.lane_change_duration


def can_change_lane(vehicle, target_lane, active_vehicles, highway, p, lane_index=None):
    """Check adjacent-lane availability and the immediate neighbours in that lane."""
    if vehicle.target_lane is not None:
        return False

    if vehicle.x >= highway.exit:
        return False

    if vehicle.lane == 0 and vehicle.x < highway.entrance:
        return False

    if target_lane not in highway.available_lanes(vehicle.x) or abs(target_lane - vehicle.lane) != 1:
        return False

    T = get_lane_change_duration(vehicle, p)
    distance = (vehicle.v + vehicle.max_acceleration * T) * T

    if vehicle.x + distance >= highway.exit:
        return False

    if lane_index is None:
        leader, follower = lane_neighbors(vehicle, target_lane, active_vehicles)
    else:
        leader, follower = lane_index.neighbors(vehicle, target_lane)

    if merge_margin(vehicle, leader, follower, p) < 0:
        return False

    # Check the implied IDM braking of both affected vehicles explicitly.
    # This is an initiation-time safety check, not a guarantee about future noise.
    for rear, front in ((vehicle, leader), (follower, vehicle)):
        if rear is None or front is None:
            continue
        gap = front.x - rear.x - front.length
        if gap < rear.min_gap:
            return False
        if idm_acceleration(rear, front) < -p.safe_deceleration - 1e-9:
            return False
    return True


def seeking_merge(vehicle, highway, p):
    """Whether an entering or exiting driver is still seeking a mandatory gap."""
    target = desired_lane(vehicle, highway)
    return (
        vehicle.route in ("entering", "exiting")
        and vehicle.target_lane is None
        and target != vehicle.lane
        and abs(target - vehicle.lane) == 1
        and target in highway.available_lanes(vehicle.x)
        and (vehicle.route != "entering" or vehicle.x >= highway.entrance)
        and highway.exit - vehicle.x > p.merge_abandon_distance
    )


def merge_requests(active_vehicles, highway, p, lane_index=None, *, entering_only=False):
    """Assign nearby target-lane followers to drivers seeking mandatory gaps.

    Courtesy lane changes retain their original ramp-only behaviour;
    cooperative braking can respond to either route.
    """
    requests = {}
    for ramp in active_vehicles:
        if entering_only and ramp.route != "entering":
            continue
        if not seeking_merge(ramp, highway, p):
            continue
        target_lane = desired_lane(ramp, highway)
        if lane_index is None:
            _, follower = lane_neighbors(ramp, target_lane, active_vehicles)
        else:
            _, follower = lane_index.neighbors(ramp, target_lane)
        if follower is not None and ramp.x - follower.x <= p.cooperation_distance:
            previous = requests.get(follower.id)
            if previous is None or ramp.x < previous.x:
                requests[follower.id] = ramp
    return requests


def change_lanes(active_vehicles, highway, p, t):
    """Prioritize route-required changes, then courtesy and discretionary changes."""
    lane_index = LaneIndex(active_vehicles)
    ordered = sorted(active_vehicles, key=lambda v: v.x, reverse=True)

    # Mandatory adjacent changes have priority over optional manoeuvres.
    for vehicle in ordered:
        if vehicle.target_lane is not None:
            continue
        target = desired_lane(vehicle, highway)
        if target != vehicle.lane and can_change_lane(
            vehicle, target, active_vehicles, highway, p, lane_index
        ):
            start_lane_change(vehicle, target, t)
            lane_index.add_occupancy(vehicle, target)

    if p.cooperative_lane_changes:
        requests = merge_requests(
            active_vehicles, highway, p, lane_index, entering_only=True
        )
        for vehicle in ordered:
            if (
                vehicle.target_lane is not None
                or vehicle.route != "through"
                or t - vehicle.last_lane_change_time < p.lane_change_cooldown
            ):
                continue
            ramp = requests.get(vehicle.id)
            if (
                ramp is not None
                and vehicle.lane in (1, 2)
                and vehicle.lane == ramp.lane + 1
            ):
                target = vehicle.lane + 1
                if can_change_lane(
                    vehicle, target, active_vehicles, highway, p, lane_index
                ):
                    start_lane_change(vehicle, target, t)
                    lane_index.add_occupancy(vehicle, target)
                    vehicle.yielded_lane = True

    # Exiting drivers have already secured their exit in lane 1.
    # Let them move into lane 0 opportunistically, after mandatory
    # and courtesy manoeuvres, without requesting additional cooperation.
    for vehicle in ordered:
        if (
            vehicle.route != "exiting"
            or vehicle.lane != 1
            or vehicle.target_lane is not None
            or vehicle.missed_exit
            or t - vehicle.last_lane_change_time < p.lane_change_cooldown
        ):
            continue
        if can_change_lane(
            vehicle, 0, active_vehicles, highway, p, lane_index
        ):
            start_lane_change(vehicle, 0, t)
            lane_index.add_occupancy(vehicle, 0)

    if not p.discretionary_lane_changes:
        return

    # Do not refill a gap in lane 2 while a nearby ramp vehicle needs it.
    merge_positions = sorted(
        ramp.x for ramp in active_vehicles
        if p.cooperative_lane_changes
        and ramp.lane == 1
        and seeking_merge(ramp, highway, p)
    )
    for vehicle in ordered:
        if (
            vehicle.target_lane is not None
            or vehicle.route != "through"
            or vehicle.lane not in (2, 3)
            or t - vehicle.last_lane_change_time < p.lane_change_cooldown
        ):
            continue
        target = 3 if vehicle.lane == 2 else 2
        if target == 2:
            i = bisect_left(merge_positions, vehicle.x - p.cooperation_distance)
            if (
                i < len(merge_positions)
                and merge_positions[i] <= vehicle.x + p.cooperation_distance
            ):
                continue
        if not can_change_lane(
            vehicle, target, active_vehicles, highway, p, lane_index
        ):
            continue
        current_leader, _ = lane_index.neighbors(vehicle, vehicle.lane)
        target_leader, _ = lane_index.neighbors(vehicle, target)
        gain = (
            idm_acceleration(vehicle, target_leader)
            - idm_acceleration(vehicle, current_leader)
        )
        if gain >= p.lane_change_min_gain:
            start_lane_change(vehicle, target, t)
            lane_index.add_occupancy(vehicle, target)
            vehicle.yielded_lane = False


def merging_acceleration(vehicle, active_vehicles, highway, p, normal_a, lane_index=None):
    """Evaluate candidate accelerations with a short constant-velocity prediction of the target lane. Never override normal IDM braking."""
    if not p.active_gap_seeking or not seeking_merge(vehicle, highway, p):
        return normal_a
    H = min(p.prediction_horizon, (highway.exit - p.merge_abandon_distance - vehicle.x) / max(vehicle.v + vehicle.max_acceleration * p.prediction_horizon, 1.0))
    if H < 0.5:
        return normal_a
    target_lane = desired_lane(vehicle, highway)
    lower = min(0.0, max(-p.merge_deceleration, (p.merge_min_speed - vehicle.v) / H))
    if normal_a < lower:
        return normal_a
    upper = min(normal_a, vehicle.max_acceleration)
    if lane_index is None:
        projected_vehicles = [
            other for other in active_vehicles
            if other.id != vehicle.id and occupies_lane(other, target_lane)
        ]
    else:
        projected_vehicles = [
            other for other in lane_index.vehicles_in_lane(target_lane)
            if other.id != vehicle.id
        ]
    projected_lane = [
        (other.x + other.v * H, other)
        for other in projected_vehicles
    ]
    projected_lane.sort(key=lambda item: item[0])
    projected_positions = [position for position, _ in projected_lane]
    candidates = np.linspace(lower, upper, 5)
    if lower <= 0 <= upper:
        candidates = np.append(candidates, 0.0)
    best_a = normal_a
    best_score = -float('inf')
    for a in candidates:
        probe_x = vehicle.x + vehicle.v * H + 0.5 * a * H ** 2
        probe_v = max(0.0, vehicle.v + a * H)
        leader, leader_x, follower, follower_x = _projected_neighbors(
            projected_lane, projected_positions, vehicle.id, probe_x
        )
        margin = _projected_merge_margin(
            vehicle, probe_x, probe_v, leader, leader_x, follower, follower_x, p
        )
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


def lateral_position(vehicle, p, t, highway):
    if vehicle.lane == 0 and vehicle.x < highway.entrance:
        return highway.ramp_lane_center(vehicle.x)

    if vehicle.target_lane is None:
        return highway.lane_center(vehicle.lane, vehicle.x)

    duration = get_lane_change_duration(vehicle, p)

    if duration <= 0:
        return highway.lane_center(vehicle.target_lane, vehicle.x)

    progress = min(1.0, max(0.0, (t - vehicle.lane_change_start) / duration))
    fraction = (1 - np.cos(np.pi * progress)) / 2

    source_y = highway.lane_center(vehicle.lane, vehicle.x)
    target_y = highway.lane_center(vehicle.target_lane, vehicle.x)

    return source_y + (target_y - source_y) * fraction
