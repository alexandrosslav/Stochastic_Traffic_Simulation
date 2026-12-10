"""Generate all Stage 3 figures and tables (SDE, Cox demand, Levy jumps, shockwaves).

Everything except the clearly labelled illustrative phantom-braking rate for the
sample-path figure uses the configuration in `config.py`; every figure is a
200 dpi PNG with labelled axes.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ScenarioConfig, SeedTree
from demand import MAINLINE_DETECTOR, load_workbook_profiles, profile_rates
from demand_sde import cox_rate, integrated_intensity_variance
from levy import phantom_deceleration, sample_phantom_events
from sde import em_vs_exact, fitted_order
from itertools import product

from shockwave import platoon_metrics, run_experiment, run_platoon
from validate_human import mean_interval

DPI = 200
SECONDS_PER_HOUR = 3600.0
TRAJECTORY_STRIDE = 5  # plot every 5th step of the space-time diagrams


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def em_convergence(cfg, tree, output):
    s3 = cfg.stage3
    table = em_vs_exact(
        s3.em_theta_per_s, s3.em_sigma, s3.em_x0, s3.em_horizon_s, s3.em_paths,
        s3.em_fine_log2, s3.em_levels, tree.rng(0, "driver_noise"),
    )
    strong = fitted_order(table.dt, table.strong_rms_error)
    weak = fitted_order(table.dt, table.weak_variance_error)
    table.to_csv(output / "em_convergence.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(table.dt, table.strong_rms_error, "o-", label=f"Strong RMS error (slope {strong:.2f})")
    ax.loglog(table.dt, table.weak_variance_error, "s-", label=f"Weak error, variance (slope {weak:.2f})")
    ax.loglog(table.dt, table.dt * table.strong_rms_error.iloc[0] / table.dt.iloc[0], "k--",
              label="Reference slope 1")
    ax.set_xlabel("Time step $\\Delta t$ (s)")
    ax.set_ylabel("Error at $T$ (same units as $X$)")
    ax.set_title("Euler-Maruyama vs exact OU: $dX=-\\theta X\\,dt+\\sigma\\,dW$")
    ax.legend()
    save(fig, output / "em_convergence.png")
    return strong, weak


def demand_paths(cfg, tree, profiles, output):
    s3 = cfg.stage3
    base, _ = profile_rates(profiles, s3.demand_hour, 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    minutes = np.arange(len(cox_rate(base, cfg.demand_sde, tree.rng(0, "demand_sde")).rates)) \
        * cfg.demand_sde.cell_s / 60
    for k in range(s3.demand_paths_shown):
        rate = cox_rate(base, cfg.demand_sde, tree.rng(k, "demand_sde"))
        ax.plot(minutes, rate.rates * SECONDS_PER_HOUR, linewidth=0.9, label=f"Sample path {k + 1}")
    ax.axhline(base.rates[0] * SECONDS_PER_HOUR, color="black", linestyle="--", label="Hourly profile $m(t)$")
    ax.set_xlabel("Time within the hour (min)")
    ax.set_ylabel("Mainline arrival intensity (veh/h)")
    ax.set_title(f"Cox demand intensity, {s3.demand_hour:02}:00 (OU deviation; assumed parameters)")
    ax.legend(fontsize="small")
    save(fig, output / "demand_sde_paths.png")
    lam = np.array([cox_rate(base, cfg.demand_sde, tree.rng(r, "demand_sde")).integral(0, SECONDS_PER_HOUR)
                    for r in range(1000)])
    theory = integrated_intensity_variance(cfg.demand_sde, base.rates[0], SECONDS_PER_HOUR)
    return {
        "mean_expected_count": base.integral(0, SECONDS_PER_HOUR),
        "mean_integrated_intensity": float(lam.mean()),
        "var_integrated_intensity": float(lam.var(ddof=1)),
        "var_integrated_intensity_theory": theory,
        "fano_factor_theory": 1 + theory / base.integral(0, SECONDS_PER_HOUR),
    }


def phantom_paths(cfg, tree, output):
    s3, ph = cfg.stage3, cfg.phantom
    illustrative = replace(ph, rate_per_av_hour=s3.sample_path_rate_per_hour)
    ages = np.linspace(0, ph.max_on_road_s, 3001)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for k in range(s3.sample_path_vehicles):
        events = sample_phantom_events(tree.child_rng(0, "levy_phantom", k), illustrative)
        pulse = np.array([-phantom_deceleration(events, a) for a in ages])
        axes[0].plot(ages, pulse, linewidth=1, label=f"AV {k + 1} ({len(events)} events)")
        axes[1].plot(ages, np.cumsum(pulse) * (ages[1] - ages[0]), linewidth=1)
    axes[0].set_ylabel("Jump part $J_t$ (m/s$^2$)")
    axes[1].set_ylabel("Cumulative velocity loss (m/s)")
    axes[1].set_xlabel("On-road time (s)")
    axes[0].set_title(
        f"Compound-Poisson phantom braking, illustrative rate {s3.sample_path_rate_per_hour:g}/AV-hour "
        "(ASSUMPTION, not a data value)")
    axes[0].legend(fontsize="small")
    save(fig, output / "phantom_braking_paths.png")


def shockwave_figures(cfg, tree, dt, ttc_threshold, output):
    s3 = cfg.stage3
    table, store = run_experiment(cfg.stage3, cfg.av, tree, dt, ttc_threshold)
    table.to_csv(output / "platoon_runs.csv", index=False)
    rows = []
    for share, group in table.groupby("share"):
        row = {"share": share}
        for metric in ("max_follower_dip_mps", "last_follower_dip_mps", "followers_affected",
                       "min_gap_m", "min_ttc_s", "ttc_episodes", "wave_speed_mps"):
            values = group[metric].dropna().to_numpy()
            if len(values) >= 2:
                mean, low, high = mean_interval(values, 0.95)
            else:
                mean = low = high = np.nan
            row.update({metric: mean, f"{metric}_ci_lower": low, f"{metric}_ci_upper": high})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "platoon_summary.csv", index=False)

    shares = (s3.platoon_shares[0], s3.platoon_shares[len(s3.platoon_shares) // 2], s3.platoon_shares[-1])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, share in zip(axes, shares):
        times, x, v, types = store[("trajectory", share)]
        rel = x - x[:, [0]]
        stride = TRAJECTORY_STRIDE
        image = ax.scatter(np.repeat(times[::stride, None], x.shape[1], 1), rel[::stride],
                           c=v[::stride], s=1, cmap="viridis", vmin=0, vmax=s3.platoon_speed_mps)
        ax.set_title(f"AV share {share:.0%} (realised {types.mean():.0%})")
        ax.set_xlabel("Time (s)")
        ax.set_xlim(s3.perturbation_start_s - 5, times[-1])
    axes[0].set_ylabel("Position relative to leader's start (m)")
    fig.colorbar(image, ax=axes, label="Speed (m/s)")
    fig.savefig(output / "shockwave_spacetime.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for share in s3.platoon_shares:
        dips = np.array(store[share])[:, 1:]
        mean = dips.mean(axis=0)
        half = [mean_interval(dips[:, j], 0.95) for j in range(dips.shape[1])]
        ax.plot(np.arange(1, dips.shape[1] + 1), mean, label=f"AV share {share:.0%}")
        ax.fill_between(np.arange(1, dips.shape[1] + 1), [h[1] for h in half], [h[2] for h in half], alpha=0.15)
    ax.axhline(s3.dip_threshold_mps, color="gray", linestyle=":", label="Threshold for 'affected'")
    ax.set_xlabel("Follower index behind the braking leader")
    ax.set_ylabel("Speed dip $D_j$ (m/s)")
    ax.set_title("Shockwave damping or amplification along the platoon (95% t interval, paired seeds)")
    ax.legend(fontsize="small")
    save(fig, output / "shockwave_dip_profile.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (metric, label) in zip(axes, (
        ("followers_affected", "Followers affected (count)"),
        ("max_follower_dip_mps", "Largest follower speed dip (m/s)"),
        ("min_gap_m", "Minimum bumper gap (m)"),
    )):
        ax.errorbar(summary.share * 100, summary[metric],
                    yerr=[summary[metric] - summary[f"{metric}_ci_lower"],
                          summary[f"{metric}_ci_upper"] - summary[metric]], fmt="o-", capsize=3)
        ax.set_xlabel("Assumed AV share (%)")
        ax.set_ylabel(label)
    fig.suptitle("Effect of AV share on one braking perturbation (assumed AV parameters)")
    save(fig, output / "shockwave_vs_share.png")
    return summary


def av_parameter_attribution(cfg, tree, dt, ttc_threshold, output):
    """Exploratory: which assumed AV parameter drives the all-AV platoon response?

    Human values are the model defaults; each AV parameter takes its assumed AV value
    or the human value (full factorial, 100% AV, paired seeds).
    """
    from models import Vehicle

    human = Vehicle(0, 0.0, 0.0, 1, "through", 0.0)
    levels = {
        "time_headway_s": (cfg.av.time_headway_s, human.time_headway),
        "max_acceleration_mps2": (cfg.av.max_acceleration_mps2, human.max_acceleration),
        "comfortable_deceleration_mps2": (cfg.av.comfortable_deceleration_mps2,
                                          human.comfortable_deceleration),
    }
    seeds = [int(tree.rng(r, "vehicle_type").integers(0, 2**63))
             for r in range(cfg.stage3.platoon_replications)]
    rows = []
    for values in product(*levels.values()):
        av = replace(cfg.av, **dict(zip(levels, values)))
        results = []
        for seed in seeds:
            times, x, v, _, vehicles = run_platoon(cfg.stage3, av, 1.0, seed, dt)
            results.append(platoon_metrics(cfg.stage3, times, x, v, vehicles, ttc_threshold)[0])
        frame = pd.DataFrame(results)
        rows.append({
            **{name: ("AV" if value == levels[name][0] else "human") for name, value in zip(levels, values)},
            "followers_affected": frame.followers_affected.mean(),
            "max_follower_dip_mps": frame.max_follower_dip_mps.mean(),
            "min_gap_m": frame.min_gap_m.mean(),
        })
    table = pd.DataFrame(rows)
    table.to_csv(output / "av_parameter_attribution.csv", index=False)
    return table


def main():
    config = ScenarioConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage3"))
    parser.add_argument("--dt", type=float, default=config.human_validation.dt_s)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists; choose a new path: {args.output}")
    root = Path(__file__).resolve().parent
    profiles = load_workbook_profiles(root / config.demand.workbook_path)
    tree = SeedTree(config.root_seed)
    args.output.mkdir(parents=True, exist_ok=False)

    strong, weak = em_convergence(config, tree, args.output)
    print(f"EM fitted order: strong {strong:.2f}, weak (variance) {weak:.2f}")
    demand = demand_paths(config, tree, profiles, args.output)
    pd.Series(demand).to_csv(args.output / "demand_sde_check.csv", header=["value"])
    print("Demand Cox check:", {k: round(v, 2) for k, v in demand.items()})
    phantom_paths(config, tree, args.output)
    summary = shockwave_figures(
        config, tree, args.dt, config.measurements.ttc_thresholds_s[0], args.output
    )
    print(summary[['share','max_follower_dip_mps','followers_affected','min_gap_m','min_ttc_s']].round(2).to_string(index=False))
    print(av_parameter_attribution(config, tree, args.dt, config.measurements.ttc_thresholds_s[0], args.output).round(2).to_string(index=False))
    print(f"Saved Stage 3 outputs to {args.output}")


if __name__ == "__main__":
    main()
