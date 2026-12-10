"""Single configuration object and the reproducible seed tree.

Every tunable number of the pipeline lives in `ScenarioConfig`. Values that are
not taken from data are marked `# ASSUMPTION`; AV values additionally carry
`# SOURCE: TODO` (added in step 1g).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SECONDS_PER_HOUR = 3600.0


@dataclass
class DemandConfig:
    # Hourly window of the weekday profile that is simulated.
    start_hour: int = 7  # ASSUMPTION: morning peak window
    n_hours: int = 1  # ASSUMPTION
    # "constant" keeps the original behaviour (TrafficParameters rates).
    mode: str = "constant"  # "constant" | "profile"
    workbook_path: str = "data/intensiteit-snelheid-export.xlsx"


@dataclass
class MeasurementConfig:
    detector_x_m: float = 450.0  # ASSUMPTION: within the weaving section
    interval_s: float = 60.0  # ASSUMPTION: one-minute aggregation
    breakdown_speed_kmh: float = 50.0  # ASSUMPTION: illustrative congestion threshold
    breakdown_duration_s: float = 300.0  # ASSUMPTION: five consecutive minutes
    ttc_thresholds_s: tuple[float, ...] = (
        1.5,  # SOURCE: Brow (1994), https://doi.org/10.1139/l94-001
        3.0,  # ASSUMPTION: exploratory threshold
        5.0,  # ASSUMPTION: exploratory threshold
    )
    hard_braking_mps2: float = 4.0  # ASSUMPTION: illustrative braking threshold


@dataclass
class HumanValidationConfig:
    hours: tuple[int, ...] = (7, 8, 12, 17)  # ASSUMPTION: requested comparison periods
    duration_s: float = 600.0  # ASSUMPTION: ten-minute preliminary runs
    dt_s: float = 0.1  # ASSUMPTION: existing time step
    candidate_dt_s: float = 0.2  # ASSUMPTION: performance experiment only
    replications: int = 5  # ASSUMPTION: exploratory sample size
    confidence: float = 0.95  # ASSUMPTION: conventional confidence level


@dataclass
class AnimationConfig:
    duration_s: float = 600.0  # ASSUMPTION: match the ten-minute validation runs
    clip_start_s: float = 540.0  # ASSUMPTION: show the final simulated minute
    frame_interval_s: float = 1.0  # ASSUMPTION: same simulated-time spacing across settings
    fps: int = 8  # ASSUMPTION: accelerated playback
    dpi: int = 80  # ASSUMPTION: GIF resolution


@dataclass
class AVConfig:
    share: float = 0.0  # ASSUMPTION: human-only default; SOURCE: TODO
    time_headway_s: float = 0.9  # ASSUMPTION; SOURCE: TODO
    headway_half_range_s: float = 0.1  # ASSUMPTION: uniform variation; SOURCE: TODO
    max_acceleration_mps2: float = 1.0  # ASSUMPTION; SOURCE: TODO
    comfortable_deceleration_mps2: float = 1.5  # ASSUMPTION; SOURCE: TODO
    noise_sigma: float = 0.0  # ASSUMPTION; SOURCE: TODO


@dataclass
class Stage1ChecksConfig:
    hour: int = 8  # ASSUMPTION: morning-peak hour used for the warm-up study
    replications: int = 5  # ASSUMPTION: exploratory sample size
    full_duration_s: float = 3600.0  # ASSUMPTION: one profile hour
    profile_duration_s: float = 600.0  # ASSUMPTION: ten-minute profiling run
    # ASSUMPTION: the workbook lists three MONICA lanes at the coordinates of
    # 0101hrr0197ra, taken to correspond to the three mainline lanes.
    mainline_lanes: int = 3
    # Model geometry (traffic.process_departures): lanes 0 and 1 are exit-branch
    # lanes after the exit; lanes 2 and 3 continue.
    exit_lanes: int = 2
    continuing_lanes: int = 2
    mser_max_fraction: float = 0.5  # ASSUMPTION: never truncate more than half
    entry_discard_s: float = 120.0  # ASSUMPTION: skip the empty-road start-up when measuring entries
    profile_top_functions: int = 12  # ASSUMPTION: rows kept in the profile table


@dataclass
class DemandSDEConfig:
    """Cox demand: lambda(t) = m(t) (1 + X_t), dX = -kappa X dt + sigma_X dW (OU)."""
    enabled: bool = False  # default keeps deterministic hourly profile
    mean_reversion_per_s: float = 1 / 300  # ASSUMPTION: five-minute correlation time
    relative_std: float = 0.15  # ASSUMPTION: stationary std of the relative deviation X
    cell_s: float = 10.0  # ASSUMPTION: intensity held constant on 10 s cells
    max_relative_deviation: float = 1.0  # ASSUMPTION: X is clipped to [-1, 1] (intensity >= 0)


@dataclass
class PhantomBrakingConfig:
    """Compound-Poisson phantom braking per AV, in on-road time."""
    rate_per_av_hour: float = 0.0  # ASSUMPTION: disabled by default; SOURCE: TODO
    max_on_road_s: float = 300.0  # ASSUMPTION: horizon over which events are pre-sampled
    depth_min_mps2: float = 2.0  # ASSUMPTION: jump size (deceleration); SOURCE: TODO
    depth_max_mps2: float = 6.0  # ASSUMPTION: uniform depth law; SOURCE: TODO
    duration_min_s: float = 1.0  # ASSUMPTION: jump duration; SOURCE: TODO
    duration_max_s: float = 3.0  # ASSUMPTION: uniform duration law; SOURCE: TODO


@dataclass
class IncidentConfig:
    """Independent Poisson lane-blocking incidents (road level)."""
    rate_per_hour: float = 0.0  # ASSUMPTION: disabled by default; SOURCE: TODO
    mean_duration_s: float = 120.0  # ASSUMPTION: exponential duration, clipped below
    max_duration_s: float = 600.0  # ASSUMPTION
    margin_m: float = 100.0  # ASSUMPTION: keep incidents away from the weave boundaries


@dataclass
class Stage3Config:
    # Euler-Maruyama convergence against the exact OU solution.
    em_theta_per_s: float = 1.0  # ASSUMPTION: test OU parameters
    em_sigma: float = 1.0  # ASSUMPTION
    em_x0: float = 1.0  # ASSUMPTION
    em_horizon_s: float = 1.0  # ASSUMPTION
    em_paths: int = 20000  # ASSUMPTION: Monte Carlo paths
    em_fine_log2: int = 12  # ASSUMPTION: reference grid has 2^12 steps
    em_levels: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)  # ASSUMPTION: step counts 2^k
    # Demand sample paths.
    demand_hour: int = 8  # ASSUMPTION
    demand_paths_shown: int = 3  # ASSUMPTION
    # Platoon shockwave experiment (single lane, free of lane changes).
    platoon_size: int = 80  # ASSUMPTION
    platoon_speed_mps: float = 22.0  # ASSUMPTION: initial equilibrium speed
    perturbation_depth_mps2: float = 4.0  # ASSUMPTION: forced leader brake depth
    perturbation_duration_s: float = 2.0  # ASSUMPTION
    perturbation_start_s: float = 20.0  # ASSUMPTION
    platoon_duration_s: float = 250.0  # ASSUMPTION
    platoon_shares: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)  # ASSUMPTION
    platoon_replications: int = 15  # ASSUMPTION
    dip_threshold_mps: float = 1.0  # ASSUMPTION: speed drop that counts as "affected"
    sample_path_vehicles: int = 3  # ASSUMPTION: AV phantom-braking paths shown
    sample_path_rate_per_hour: float = 120.0  # ASSUMPTION: illustrative rate for the figure only


@dataclass
class PipelineConfig:
    """Shared settings of `run_pipeline` (Stages 4-6)."""
    hour: int = 8  # ASSUMPTION: morning-peak demand profile
    duration_s: float = 420.0  # ASSUMPTION: finite-horizon runs, not steady state
    discard_s: float = 120.0  # ASSUMPTION: skip the empty-road start-up in window metrics
    dt_s: float = 0.1
    # Defaults of the "human" parameters = current model defaults (not calibrated).
    human_v0_kmh: float = 100.0
    human_time_headway_s: float = 1.2
    human_max_acceleration: float = 1.5
    human_comfortable_deceleration: float = 2.0
    human_sigma: float = 0.0
    phantom_rate_per_av_hour: float = 2.0  # ASSUMPTION: central scenario; SOURCE: TODO
    phantom_depth_mean_mps2: float = 4.0  # ASSUMPTION: depth range is mean +/- 1; SOURCE: TODO
    # Objective weights (ASSUMPTION): seconds of equivalent delay.
    w_failed_merge_s: float = 600.0  # per failed merge per admitted vehicle
    w_missed_exit_s: float = 600.0  # per missed exit per admitted vehicle
    w_breakdown_s: float = 600.0  # times the breakdown probability
    w_near_miss_s: float = 60.0  # per critical episode per 1,000 admitted vehicles
    # Working criterion supplied by the user (a scenario criterion, not a standard).
    near_miss_limit_per_1000: float = 0.5
    ucb_confidence: float = 0.95  # ASSUMPTION: one-sided exact Poisson bound
    # Decision lattice for simulated annealing, sweeps and grids.
    share_levels: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))
    speed_cap_levels_kmh: tuple[float, ...] = (80.0, 100.0, 130.0)  # ASSUMPTION; 130 is non-binding
    meter_levels_veh_per_h: tuple[float | None, ...] = (None, 900.0, 600.0, 400.0)  # ASSUMPTION
    # Replication-index offsets so each stage uses disjoint seeds from the one tree.
    seed_calibration: int = 0
    seed_annealing: int = 100
    seed_sensitivity: int = 2000
    seed_validation: int = 1000


@dataclass
class CalibrationConfig:
    hours: tuple[int, ...] = (7, 8, 12)  # ASSUMPTION: calibration hours the model can represent
    # Held out: the workbook's 17:00 speed (30 km/h) lies far below any simulated speed.
    holdout_hours: tuple[int, ...] = (17,)
    # Uniform priors (ASSUMPTION; broad but physically plausible).
    prior_bounds: dict = field(default_factory=lambda: {
        "human_v0_kmh": (90.0, 130.0), "human_time_headway_s": (0.8, 2.0),
        "human_max_acceleration": (0.8, 2.5), "human_comfortable_deceleration": (1.0, 3.5),
        "human_sigma": (0.0, 0.3),
    })
    design_n: int = 96  # ASSUMPTION: Sobol design of simulator runs per hour
    chains: int = 4
    iterations: int = 6000
    pilot: int = 1000
    burn_in: int = 2000
    thin: int = 5
    discrepancy_rel: float = 0.10  # ASSUMPTION: relative model+data error (workbook has no variances)
    ppc_draws: int = 10
    synthetic_truth: dict = field(default_factory=lambda: {
        "human_v0_kmh": 112.0, "human_time_headway_s": 1.4, "human_max_acceleration": 1.3,
        "human_comfortable_deceleration": 2.4, "human_sigma": 0.10,
    })
    synthetic_replications: int = 2
    constrained_ratio: float = 0.7  # ASSUMPTION: posterior/prior std below this = "constrained"
    propagation_draws: int = 30
    propagation_share: float = 0.5  # ASSUMPTION


@dataclass
class AnnealingConfig:
    iterations: int = 40  # ASSUMPTION
    restarts: int = 8  # ASSUMPTION
    schedules: tuple[str, ...] = ("geometric", "linear")
    t0_fraction: float = 0.03  # ASSUMPTION: start temperature as a fraction of the baseline cost
    t_end_fraction: float = 0.001  # ASSUMPTION
    replications: int = 3  # common random numbers shared by all candidates
    validation_replications: int = 12
    coarse_share_levels: tuple[float, ...] = (0.0, 0.5, 1.0)  # ASSUMPTION: coarse grid


@dataclass
class SensitivityConfig:
    design_n: int = 256  # ASSUMPTION: Sobol design of paired simulator runs
    oat_replications: int = 3
    morris_trajectories: int = 100
    sobol_base_n: int = 1024  # emulator evaluations use this base sample size
    convergence_ns: tuple[int, ...] = (128, 256, 512, 1024)
    bootstrap_resamples: int = 100
    phase_shares: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
    phase_rates_per_hour: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)  # ASSUMPTION
    phase_replications: int = 5
    scenario_levels: int = 2  # low/high for the leading factors
    factor_ranges: dict = field(default_factory=lambda: {  # ASSUMPTION; SOURCE: TODO for AV factors
        "av_share": (0.0, 1.0), "av_time_headway_s": (0.6, 1.2), "av_max_acceleration": (0.8, 2.0),
        "av_comfortable_deceleration": (1.0, 2.5), "phantom_rate": (0.0, 40.0),
        "phantom_depth": (2.0, 6.0), "demand_scale": (0.8, 1.1), "demand_cv": (0.0, 0.25),
        "incident_rate": (0.0, 20.0), "speed_cap": (80.0, 130.0), "ramp_meter": (400.0, 1200.0),
    })


@dataclass
class Budget:
    """Scale factors that shrink every experiment for a quick end-to-end run."""
    name: str = "full"
    calibration_design: int = 96
    mcmc_iterations: int = 6000
    sa_iterations: int = 40
    sa_restarts: int = 8
    validation_replications: int = 12
    gsa_design: int = 256
    sobol_base_n: int = 1024
    phase_replications: int = 5
    phase_grid: int = 6
    share_stride: int = 1  # use every k-th share level in lattices
    sa_replications: int = 3
    oat_replications: int = 3


BUDGETS = {
    "full": Budget(),
    "quick": Budget("quick", 32, 2000, 25, 3, 4, 64, 256, 2, 4, 2, 2, 2),
}


@dataclass
class ScenarioConfig:
    demand: DemandConfig = field(default_factory=DemandConfig)
    measurements: MeasurementConfig = field(default_factory=MeasurementConfig)
    root_seed: int = 20261210  # ASSUMPTION: arbitrary fixed root entropy
    human_validation: HumanValidationConfig = field(default_factory=HumanValidationConfig)
    animation: AnimationConfig = field(default_factory=AnimationConfig)
    av: AVConfig = field(default_factory=AVConfig)
    stage1: Stage1ChecksConfig = field(default_factory=Stage1ChecksConfig)
    demand_sde: DemandSDEConfig = field(default_factory=DemandSDEConfig)
    phantom: PhantomBrakingConfig = field(default_factory=PhantomBrakingConfig)
    incidents: IncidentConfig = field(default_factory=IncidentConfig)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    annealing: AnnealingConfig = field(default_factory=AnnealingConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)


# Fixed stream order: adding a stream at the END keeps old streams unchanged.
STREAM_NAMES = (
    "arrivals_highway",
    "arrivals_ramp",
    "vehicle_attributes",
    "vehicle_type",
    "driver_noise",
    "demand_sde",
    "levy_phantom",
    "levy_incident",
    "lane_change",
    "simulation",
)


class SeedTree:
    """root -> replication -> named stream, via SeedSequence spawn keys.

    Common random numbers: the generator for (replication r, stream s) depends
    only on (root, r, s), never on the policy or AV share being evaluated, so
    two settings evaluated with the same r see the same underlying randomness.
    """

    def __init__(self, root_seed: int):
        self.root_seed = int(root_seed)

    def rng(self, replication: int, stream: str) -> np.random.Generator:
        key = (int(replication), STREAM_NAMES.index(stream))
        return np.random.default_rng(
            np.random.SeedSequence(self.root_seed, spawn_key=key)
        )

    def child_rng(self, replication: int, stream: str, index: int) -> np.random.Generator:
        """Independent generator per (replication, stream, item), e.g. per vehicle id.

        Item-level streams keep common random numbers paired across candidates even
        when the number of draws per item differs.
        """
        key = (int(replication), STREAM_NAMES.index(stream), int(index))
        return np.random.default_rng(
            np.random.SeedSequence(self.root_seed, spawn_key=key)
        )
