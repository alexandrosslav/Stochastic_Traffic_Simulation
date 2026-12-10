from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

VEHICLE_TYPES = ("human", "av")

@dataclass
class Highway:
    weaving_length: float = 900.0
    upstream_length: float = 500.0
    downstream_length: float = 500.0
    divergence_length: float = 400.0
    lane_width: float = 3.5
    speed_limit: float = 100 / 3.6

    @property
    def start(self):
        return -self.upstream_length

    @property
    def entrance(self):
        return 0.0

    @property
    def exit(self):
        return self.weaving_length

    @property
    def end(self):
        return self.exit + self.downstream_length

    def available_lanes(self, x):
        if x >= self.end:
            return []

        if x < self.entrance:
            return [1, 2, 3]

        return [0, 1, 2, 3]

    def lane_center(self, lane, x):
        if lane not in (0, 1) or self.divergence_length <= 0:
            return float(lane)

        progress = min(1.0, max(0.0, (x - self.exit) / self.divergence_length))
        progress = progress * progress * (3 - 2 * progress)
        return lane - 2 * progress

    def ramp_lane_center(self, x):
        ramp_length = self.entrance - self.start
        if ramp_length <= 0:
            return 0.0

        progress = min(1.0, max(0.0, (x - self.start) / ramp_length))
        progress = progress * progress * (3 - 2 * progress)
        return -2 * (1 - progress)


@dataclass
class Vehicle:
    id: int
    x: float
    v: float
    lane: int
    route: str
    arrival_time: float

    # Physical characteristics
    length: float = 4.5
    width: float = 1.8

    # Driver characteristics
    desired_speed: float = 100 / 3.6
    max_acceleration: float = 1.5
    comfortable_deceleration: float = 2.0
    time_headway: float = 1.2
    reaction_time: float = 0.8
    min_gap: float = 2.0

    # Simulation statistics
    lane_changes: int = 0
    hard_brakes: int = 0
    missed_exit: bool = False
    completed: bool = False
    failed_merge: bool = False
    yielded_lane: bool = False
    last_lane_change_time: float = -float("inf")
    target_lane: int | None = None
    lane_change_start: float | None = None
    lane_change_duration: float | None = None
    vehicle_type: Literal["human", "av"] = "human"
    driver_noise_sigma: float | None = None

    # Stage 3: coloured noise state, Levy phantom-braking schedule, lane blockers.
    noise_state: float | None = None
    noise_rng: object = field(default=None, repr=False, compare=False)
    phantom_events: tuple = ()  # (start_s, end_s, depth_mps2) in on-road time
    on_road_time: float = 0.0
    blocker: bool = False


@dataclass
class DrivingParameters:
    safe_deceleration: float = 6.0
    merge_min_speed: float = 45 / 3.6
    merge_deceleration: float = 2.5
    merge_abandon_distance: float = 50.0
    prediction_horizon: float = 3.0
    cooperation_distance: float = 80.0
    lane_change_cooldown: float = 2.0
    lane_change_duration: float = 3.0
    yield_deceleration: float = 2.5

    active_gap_seeking: bool = True
    relaxed_gap_acceptance: bool = True
    cooperative_lane_changes: bool = True
    cooperative_braking: bool = False
    heterogeneous_drivers: bool = False
    stochastic_lane_changes: bool = False
    sigma: float = 0.0
    # "white": dv = a dt + sigma dW (sigma in m/s^1.5). "ou": dv = (a + xi) dt with
    # dxi = -xi/tau dt + sqrt(2/tau) sigma dW, so sigma is the stationary std of xi (m/s^2).
    noise_model: str = "white"
    ou_time_scale_s: float = 5.0  # ASSUMPTION: correlation time tau of coloured noise

    # Optional speed-motivated lane changes between continuing lanes.
    discretionary_lane_changes: bool = False
    lane_change_min_gain: float = 0.3  # m/s^2

    time_headway: float = 1.2
    max_acceleration: float = 1.5
    comfortable_deceleration: float = 2.0


@dataclass
class TrafficParameters:
    # Weekday mean intensity for 08:00-08:59, converted from vehicles/hour.
    highway_arrival_rate: float = 6363.1 / 3600
    ramp_arrival_rate: float = 1043.9 / 3600
    exit_probability: float = 0.2
    highway_entry_speed: float = 90 / 3.6
    ramp_entry_speed: float = 70 / 3.6

    fixed_highway_entry: bool = False
    highway_entry_min_gap: float = 30.0
    physical_upstream_queue: bool = False
    # Control: ramp-metering release rate in veh/h; None keeps the original admission.
    ramp_meter_veh_per_h: float | None = None


