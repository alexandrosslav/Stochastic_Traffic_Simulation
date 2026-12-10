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
class ScenarioConfig:
    demand: DemandConfig = field(default_factory=DemandConfig)
    root_seed: int = 20261210  # ASSUMPTION: arbitrary fixed root entropy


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
