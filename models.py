from dataclasses import dataclass

@dataclass
class Highway:
    weaving_length: float = 300.0
    upstream_length: float = 500.0
    downstream_length: float = 500.0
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
        if not self.start <= x < self.end:
            return []

        if self.entrance <= x < self.exit:
            return [0, 1, 2]

        return [1, 2]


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

    # Driver characteristics
    desired_speed: float = 100 / 3.6
    max_acceleration: float = 1.5
    comfortable_deceleration: float = 2.0
    time_headway: float = 1.5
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


@dataclass
class DrivingParameters:
    safe_deceleration: float = 4.0
    merge_min_speed: float = 60 / 3.6
    merge_deceleration: float = 1.5
    merge_abandon_distance: float = 100.0
    prediction_horizon: float = 3.0
    cooperation_distance: float = 80.0
    lane_change_cooldown: float = 2.0
    lane_change_duration: float = 4.0
    yield_deceleration: float = 1.5

    active_gap_seeking: bool = True
    relaxed_gap_acceptance: bool = True
    cooperative_lane_changes: bool = True
    cooperative_braking: bool = False
    heterogeneous_drivers: bool = False
    stochastic_lane_changes: bool = False
    sigma: float = 0.0


@dataclass
class TrafficParameters:
    highway_arrival_rate: float = 1800 / 3600
    ramp_arrival_rate: float = 400 / 3600
    exit_probability: float = 0.2
    highway_entry_speed: float = 90 / 3.6
    ramp_entry_speed: float = 70 / 3.6


