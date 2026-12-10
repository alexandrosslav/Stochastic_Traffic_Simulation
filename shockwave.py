r"""Shockwave of one braking perturbation in a single-lane platoon, by AV share.

A platoon of identical-route vehicles starts at the IDM equilibrium gap
$s_e(v)=\frac{s_0+vT_i}{\sqrt{1-(v/v_0)^4}}$ of each follower (its own $T_i$), and
the leader brakes with a forced pulse of depth $d$ for $\tau$ seconds (the same
perturbation for every AV share, so only the followers differ). Per follower $j$ the
speed dip is $D_j=v_{eq}-\min_{t}v_j(t)$; the perturbation is *damped* if $D_j$
decreases with $j$ and *amplified* if it grows. The backward wave speed is the
inverse slope of the time of the speed minimum against distance behind the leader.
Types are assigned with the shared AV mark stream, so the set of AVs at share $q$ is
contained in the set at share $q'>q$ (paired across shares).

These runs use the assumed, uncalibrated AV parameters and carry no safety claim:
min TTC and TTC episodes are simulation proxies for a single perturbation.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from config import AVConfig, SeedTree
from models import DrivingParameters, Highway, Vehicle
from simulation import move_vehicles
from traffic import assign_av_types

UPSTREAM_LENGTH_M = 9000.0  # long road so the platoon stays on the modelled lanes
DOWNSTREAM_LENGTH_M = 8000.0
LEADER_START_M = -3000.0
PLATOON_LANE = 2
CONFIDENCE = 0.95


def equilibrium_gap(vehicle, speed):
    return (vehicle.min_gap + speed * vehicle.time_headway) / np.sqrt(
        1.0 - (speed / vehicle.desired_speed) ** 4
    )


def build_platoon(cfg, av_config, share, seed):
    vehicles = [
        Vehicle(i, 0.0, cfg.platoon_speed_mps, PLATOON_LANE, "through", 0.0)
        for i in range(cfg.platoon_size)
    ]
    assign_av_types(vehicles, replace(av_config, share=share), seed)
    # The leader cruises at the platoon speed; the forced brake is the only perturbation.
    vehicles[0].desired_speed = cfg.platoon_speed_mps
    vehicles[0].phantom_events = (
        (cfg.perturbation_start_s,
         cfg.perturbation_start_s + cfg.perturbation_duration_s,
         cfg.perturbation_depth_mps2),
    )
    vehicles[0].x = LEADER_START_M
    for leader, follower in zip(vehicles, vehicles[1:]):
        follower.x = leader.x - leader.length - equilibrium_gap(follower, cfg.platoon_speed_mps)
    return vehicles


def run_platoon(cfg, av_config, share, seed, dt):
    highway = Highway(upstream_length=UPSTREAM_LENGTH_M, downstream_length=DOWNSTREAM_LENGTH_M)
    vehicles = build_platoon(cfg, av_config, share, seed)
    params = DrivingParameters()
    steps = int(round(cfg.platoon_duration_s / dt))
    x = np.empty((steps + 1, len(vehicles)))
    v = np.empty_like(x)
    x[0] = [veh.x for veh in vehicles]
    v[0] = [veh.v for veh in vehicles]
    for k in range(steps):
        move_vehicles(vehicles, dt, highway, params)
        x[k + 1] = [veh.x for veh in vehicles]
        v[k + 1] = [veh.v for veh in vehicles]
    times = np.arange(steps + 1) * dt
    types = np.array([veh.vehicle_type == "av" for veh in vehicles])
    return times, x, v, types, vehicles


def platoon_metrics(cfg, times, x, v, vehicles, ttc_threshold):
    start = int(np.searchsorted(times, cfg.perturbation_start_s))
    dips = cfg.platoon_speed_mps - v[start:].min(axis=0)
    followers = dips[1:]
    affected = np.flatnonzero(followers >= cfg.dip_threshold_mps)
    reach = int(affected.max()) + 1 if len(affected) else 0
    lengths = np.array([veh.length for veh in vehicles])
    gap = x[:, :-1] - x[:, 1:] - lengths[:-1]
    closing = v[:, 1:] - v[:, :-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where(closing > 0, gap / closing, np.inf)
    inside = ttc <= ttc_threshold
    episodes = int((inside[1:] & ~inside[:-1]).sum() + inside[0].sum())
    wave_speed = np.nan
    if len(affected) >= 3:
        arrival = times[start + v[start:].argmin(axis=0)][1:][affected]
        distance = (x[0, 0] - x[0, 1:])[affected]
        slope = np.polyfit(distance, arrival, 1)[0]
        wave_speed = 1.0 / slope if slope > 0 else np.nan
    return {
        "leader_dip_mps": float(dips[0]),
        "max_follower_dip_mps": float(followers.max()),
        "last_follower_dip_mps": float(followers[-1]),
        "followers_affected": reach,
        "min_ttc_s": float(ttc[start:].min()),
        "ttc_episodes": episodes,
        "min_gap_m": float(gap[start:].min()),
        "wave_speed_mps": wave_speed,
    }, dips


def run_experiment(cfg, av_config, tree, dt, ttc_threshold):
    rows, dip_profiles = [], {}
    for replication in range(cfg.platoon_replications):
        seed = int(tree.rng(replication, "vehicle_type").integers(0, 2**63))
        for share in cfg.platoon_shares:
            times, x, v, types, vehicles = run_platoon(cfg, av_config, share, seed, dt)
            metrics, dips = platoon_metrics(cfg, times, x, v, vehicles, ttc_threshold)
            rows.append({"share": share, "replication": replication,
                         "realised_av_share": float(types.mean()), **metrics})
            dip_profiles.setdefault(share, []).append(dips)
            if replication == 0:
                dip_profiles.setdefault(("trajectory", share), (times, x, v, types))
    return pd.DataFrame(rows), dip_profiles
