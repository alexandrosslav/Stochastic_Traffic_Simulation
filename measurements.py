"""Virtual detector and travel-time measurements.

Flow is $q=3600n/\\Delta t$ veh/h; time-mean speed is
$\\bar v=\\sum_i v_i/n$ over vehicles crossing the detector.
"""
import math
from bisect import bisect_right

from lane_changing import LaneIndex
from models import VEHICLE_TYPES


class TrafficMeasurements:
    def __init__(self, config, highway, duration):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("measurement duration must be finite and positive")
        if not math.isfinite(config.detector_x_m) or not highway.start < config.detector_x_m < highway.end:
            raise ValueError("detector must be strictly inside the simulated road")
        if config.detector_x_m == highway.entrance:
            raise ValueError("detector cannot coincide with the ramp insertion point")
        if not math.isfinite(config.interval_s) or config.interval_s <= 0:
            raise ValueError("detector interval must be finite and positive")
        if not math.isfinite(config.breakdown_speed_kmh) or config.breakdown_speed_kmh < 0:
            raise ValueError("breakdown speed must be finite and nonnegative")
        if not math.isfinite(config.breakdown_duration_s) or config.breakdown_duration_s <= 0:
            raise ValueError("breakdown duration must be finite and positive")
        if (not config.ttc_thresholds_s
                or any(not math.isfinite(t) or t <= 0 for t in config.ttc_thresholds_s)
                or len(set(config.ttc_thresholds_s)) != len(config.ttc_thresholds_s)):
            raise ValueError("TTC thresholds must be distinct finite positive values")
        if not math.isfinite(config.hard_braking_mps2) or config.hard_braking_mps2 <= 0:
            raise ValueError("hard-braking threshold must be finite and positive")
        self.config = config
        self.duration = duration
        count = math.ceil(duration / config.interval_s)
        self.edges = [min(i * config.interval_s, duration) for i in range(count + 1)]
        self.counts = [[0] * 4 for _ in range(count)]
        self.speed_sums = [[0.0] * 4 for _ in range(count)]
        self.queue_integrals = [0.0] * count
        self.travel_times = []
        self.ttc_counts = {threshold: 0 for threshold in config.ttc_thresholds_s}
        self.ttc_counts_by_type = {
            threshold: {
                follower: {leader: 0 for leader in VEHICLE_TYPES}
                for follower in VEHICLE_TYPES
            }
            for threshold in config.ttc_thresholds_s
        }
        self.active_near_misses = set()
        self.active_brakes = set()
        self.hard_braking_events = 0
        self.hard_braking_by_type = {vehicle_type: 0 for vehicle_type in VEHICLE_TYPES}
        self.min_ttc_s = None

    def record_queue(self, t0, t1, queue_length):
        while t0 < t1:
            index = min(bisect_right(self.edges, t0) - 1, len(self.counts) - 1)
            end = min(t1, self.edges[index + 1])
            self.queue_integrals[index] += queue_length * (end - t0)
            t0 = end

    def record_movement(self, vehicles, previous_positions, t0, t1, road_end):
        for vehicle, previous_x in zip(vehicles, previous_positions):
            distance = vehicle.x - previous_x
            if distance <= 0:
                continue
            detector = self.config.detector_x_m
            if previous_x < detector <= vehicle.x:
                crossing = t0 + (t1 - t0) * (detector - previous_x) / distance
                index = min(bisect_right(self.edges, crossing) - 1, len(self.counts) - 1)
                lane = vehicle.lane
                self.counts[index][lane] += 1
                self.speed_sums[index][lane] += vehicle.v * 3.6
            if previous_x < road_end <= vehicle.x:
                crossing = t0 + (t1 - t0) * (road_end - previous_x) / distance
                self.travel_times.append(crossing - vehicle.arrival_time)

    def record_safety(self, vehicles, previous_speeds, dt):
        lane_index = LaneIndex(vehicles)
        current_near_misses = set()
        current_brakes = set()
        for vehicle, previous_speed in zip(vehicles, previous_speeds):
            if vehicle.blocker:
                continue
            if (previous_speed - vehicle.v) / dt >= self.config.hard_braking_mps2:
                current_brakes.add(vehicle.id)
            for leader in lane_index.leaders(vehicle):
                if leader.blocker:
                    continue
                gap = leader.x - vehicle.x - leader.length
                closing_speed = vehicle.v - leader.v
                if gap <= 0:
                    ttc = 0.0
                elif closing_speed > 0:
                    ttc = gap / closing_speed
                else:
                    continue
                if self.min_ttc_s is None or ttc < self.min_ttc_s:
                    self.min_ttc_s = ttc
                for threshold in self.ttc_counts:
                    if ttc <= threshold:
                        current_near_misses.add((vehicle.id, leader.id, threshold))
        vehicle_types = {vehicle.id: vehicle.vehicle_type for vehicle in vehicles}
        for follower_id, leader_id, threshold in current_near_misses - self.active_near_misses:
            self.ttc_counts[threshold] += 1
            self.ttc_counts_by_type[threshold][vehicle_types[follower_id]][vehicle_types[leader_id]] += 1
        new_brakes = current_brakes - self.active_brakes
        self.hard_braking_events += len(new_brakes)
        for vehicle_id in new_brakes:
            self.hard_braking_by_type[vehicle_types[vehicle_id]] += 1
        self.active_near_misses = current_near_misses
        self.active_brakes = current_brakes

    def results(self, vehicles, admitted_count=None):
        intervals = []
        slow_duration = 0.0
        breakdown = False
        for index, (counts, speed_sums) in enumerate(zip(self.counts, self.speed_sums)):
            start = self.edges[index]
            end = self.edges[index + 1]
            n = sum(counts)
            speed = sum(speed_sums) / n if n else None
            if speed is not None and speed < self.config.breakdown_speed_kmh:
                slow_duration += end - start
                breakdown = breakdown or slow_duration >= self.config.breakdown_duration_s
            else:
                slow_duration = 0.0
            intervals.append({
                "start_s": start,
                "end_s": end,
                "count": n,
                "flow_veh_per_hour": n * 3600 / (end - start),
                "time_mean_speed_kmh": speed,
                "lane_counts": tuple(counts),
                "lane_time_mean_speed_kmh": tuple(
                    total / count if count else None
                    for count, total in zip(counts, speed_sums)
                ),
                "mean_waiting_queue": self.queue_integrals[index] / (end - start),
            })
        censored = [
            self.duration - vehicle.arrival_time
            for vehicle in vehicles if not vehicle.completed
        ]
        return {
            "detector_x_m": self.config.detector_x_m,
            "intervals": intervals,
            "breakdown_observed": breakdown,
            "completed_travel_times_s": self.travel_times,
            "unfinished_travel_time_lower_bounds_s": censored,
            "near_miss_events_by_ttc_s": dict(self.ttc_counts),
            "near_miss_events_by_vehicle_type": {
                threshold: {
                    follower: dict(leaders)
                    for follower, leaders in follower_counts.items()
                }
                for threshold, follower_counts in self.ttc_counts_by_type.items()
            },
            "near_miss_events_per_1000_admitted": {
                threshold: count * 1000 / admitted_count if admitted_count else None
                for threshold, count in self.ttc_counts.items()
            },
            "admitted_vehicle_count": admitted_count,
            "minimum_ttc_s": self.min_ttc_s,
            "hard_braking_events": self.hard_braking_events,
            "hard_braking_events_by_vehicle_type": dict(self.hard_braking_by_type),
        }
