r"""run_pipeline(theta, policy, seed) -> metrics, plus the objective and decision rule.

Objective (seconds of equivalent delay per admitted vehicle, weights ASSUMPTIONS):
$$J=\bar T_{sys}+w_{fm}\,\frac{\#\text{failed merges}}{n_{adm}}+w_{me}\,\frac{\#\text{missed exits}}{n_{adm}}
 +w_{bd}\,P_{bd}+w_{nm}\,\frac{\#\text{critical TTC episodes}}{n_{adm}/1000},$$
where $\bar T_{sys}$ is the mean time in system with unfinished trips right-censored
at their elapsed time (a lower bound that includes boundary waiting).

Working safety criterion (user-supplied scenario criterion, not a standard): the
critical TTC<=1.5 s episode rate must stay below 0.5 per 1,000 admitted vehicles. With
$k$ pooled episodes over exposure $E$ (thousand admitted vehicles) and Poisson
counts, the exact one-sided upper bound is
$$\lambda_U=\chi^2_{\alpha,\,2(k+1)}/(2E),$$
and a share is *supported* only if $\lambda_U\le 0.5$ (ASSUMPTION: no overdispersion).
Common random numbers: every stream derives from `SeedTree(seed)`, so candidates
evaluated with the same seed see identical arrivals, AV marks and phantom schedules.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import os

import numpy as np
from scipy import stats

from config import (
    AVConfig, DemandSDEConfig, IncidentConfig, PhantomBrakingConfig, ScenarioConfig, SeedTree,
)
from demand import PiecewiseConstantRate, load_workbook_profiles, profile_rates
from demand_sde import cox_rate
from models import DrivingParameters, Highway, TrafficParameters
from simulation import simulate

CONFIG = ScenarioConfig()
KMH = 3.6
SECONDS_PER_HOUR = 3600.0
CRITICAL_TTC_INDEX = 0  # ttc_thresholds_s[0] = 1.5 s


@lru_cache(maxsize=None)
def _base_rates(hour):
    profiles = load_workbook_profiles(CONFIG.demand.workbook_path)
    return profile_rates(profiles, hour, 1)


def replication_seeds(n, offset):
    tree = SeedTree(CONFIG.root_seed)
    return [int(tree.rng(offset + r, "simulation").integers(0, 2**63)) for r in range(n)]


def run_pipeline(theta=None, policy=None, seed=0, hour=None):
    """One simulation; `theta` = uncertain inputs, `policy` = controls (both dicts)."""
    cfg = CONFIG.pipeline
    th, pol = dict(theta or {}), dict(policy or {})
    hour = cfg.hour if hour is None else hour
    cap = pol.get("speed_cap_kmh")
    v0 = th.get("human_v0_kmh", cfg.human_v0_kmh)
    human_attrs = {
        "desired_speed": (v0 if cap is None else min(v0, cap)) / KMH,
        "time_headway": th.get("human_time_headway_s", cfg.human_time_headway_s),
        "max_acceleration": th.get("human_max_acceleration", cfg.human_max_acceleration),
        "comfortable_deceleration": th.get(
            "human_comfortable_deceleration", cfg.human_comfortable_deceleration),
    }
    av = AVConfig(
        share=pol.get("av_share", 0.0),
        time_headway_s=th.get("av_time_headway_s", CONFIG.av.time_headway_s),
        max_acceleration_mps2=th.get("av_max_acceleration", CONFIG.av.max_acceleration_mps2),
        comfortable_deceleration_mps2=th.get(
            "av_comfortable_deceleration", CONFIG.av.comfortable_deceleration_mps2),
    )
    depth = th.get("phantom_depth", cfg.phantom_depth_mean_mps2)
    phantom = PhantomBrakingConfig(
        rate_per_av_hour=th.get("phantom_rate", cfg.phantom_rate_per_av_hour),
        depth_min_mps2=max(0.5, depth - 1.0), depth_max_mps2=depth + 1.0,
    )
    incidents = IncidentConfig(rate_per_hour=th.get("incident_rate", 0.0))
    mainline, ramp = _base_rates(hour)
    scale = th.get("demand_scale", 1.0)
    cv = th.get("demand_cv", 0.0)
    rates = []
    for k, base in enumerate((mainline, ramp)):
        scaled = PiecewiseConstantRate(base.rates * SECONDS_PER_HOUR * scale, step=base.step)
        if cv > 0:
            sde = DemandSDEConfig(enabled=True, relative_std=cv)
            scaled = cox_rate(scaled, sde, SeedTree(seed).rng(k, "demand_sde"))
        rates.append(scaled)
    result = simulate(
        Highway(), TrafficParameters(ramp_meter_veh_per_h=pol.get("ramp_meter_veh_per_h")),
        duration=cfg.duration_s, dt=cfg.dt_s, seed=seed,
        p=DrivingParameters(sigma=th.get("human_sigma", cfg.human_sigma)),
        record_frames=False, highway_rate=rates[0], ramp_rate=rates[1],
        measurement_config=CONFIG.measurements, av_config=av, phantom_config=phantom,
        incident_config=incidents, human_attrs=human_attrs,
    )
    return summarise(result, cfg)


def summarise(result, cfg):
    m, vehicles = result["measurements"], result["vehicles"]
    window = [r for r in m["intervals"] if r["start_s"] >= cfg.discard_s]
    length = sum(r["end_s"] - r["start_s"] for r in window)
    count = sum(r["count"] for r in window)
    speed = (sum(r["count"] * r["time_mean_speed_kmh"] for r in window if r["count"]) / count
             if count else np.nan)
    admitted = max(m["admitted_vehicle_count"], 1)
    censored = m["unfinished_travel_time_lower_bounds_s"]
    time_in_system = (sum(m["completed_travel_times_s"]) + sum(censored)) / max(len(vehicles), 1)
    episodes = m["near_miss_events_by_ttc_s"][CONFIG.measurements.ttc_thresholds_s[CRITICAL_TTC_INDEX]]
    vehicle_hours = sum(result["active_counts"]) * cfg.dt_s / SECONDS_PER_HOUR
    return {
        "flow_veh_per_h": count * SECONDS_PER_HOUR / length, "speed_kmh": speed,
        "travel_time_s": time_in_system, "admitted": admitted,
        "completed": len(result["completed_vehicles"]),
        "final_queue": result["queue_lengths"][-1],
        "failed_merges": sum(v.failed_merge for v in vehicles),
        "missed_exits": sum(v.missed_exit for v in vehicles),
        "breakdown": float(m["breakdown_observed"]),
        "critical_episodes": episodes, "vehicle_hours": vehicle_hours,
        "hard_braking": m["hard_braking_events"],
        "min_ttc_s": m["minimum_ttc_s"] if m["minimum_ttc_s"] is not None else np.nan,
    }


def objective(metrics, cfg=None):
    cfg = cfg or CONFIG.pipeline
    n = metrics["admitted"]
    return (metrics["travel_time_s"]
            + cfg.w_failed_merge_s * metrics["failed_merges"] / n
            + cfg.w_missed_exit_s * metrics["missed_exits"] / n
            + cfg.w_breakdown_s * metrics["breakdown"]
            + cfg.w_near_miss_s * metrics["critical_episodes"] / (n / 1000.0))


def poisson_upper_bound(episodes, admitted_thousands, confidence):
    """Exact one-sided upper confidence bound for a Poisson rate per 1,000 admitted."""
    return stats.chi2.ppf(confidence, 2 * (episodes + 1)) / (2.0 * admitted_thousands)


def meets_criterion(runs, cfg=None):
    """Pooled exact-Poisson rule: supported only if the upper bound is within the limit."""
    cfg = cfg or CONFIG.pipeline
    episodes = sum(r["critical_episodes"] for r in runs)
    exposure = sum(r["admitted"] for r in runs) / 1000.0
    bound = poisson_upper_bound(episodes, exposure, cfg.ucb_confidence)
    return bound <= cfg.near_miss_limit_per_1000, episodes / exposure, bound, exposure


def _job(job):
    theta, policy, seed, hour = job
    return run_pipeline(theta, policy, seed, hour)


_POOL = None


def run_many(jobs):
    """Run (theta, policy, seed, hour) jobs in parallel, preserving order."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1))
    return list(_POOL.map(_job, jobs, chunksize=1))
