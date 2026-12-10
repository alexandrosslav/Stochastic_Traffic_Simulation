r"""Stage 6: global sensitivity analysis, phase diagram and recommendation inputs.

Output of interest (net benefit of AVs): $\Delta J=J(\text{share }q)-J(\text{share }0)$ for
paired runs sharing every other factor and the random seed; $\Delta J<0$ means AVs help.
Methods: one-at-a-time (tornado, direct simulator runs); then Morris elementary effects
$\mu^*$ and Sobol first-order $S_i$ and total $S_{T_i}$ indices (SALib) computed on a GP
emulator trained on a Sobol design of paired simulator runs (the simulator is too slow
for $N(2D+2)$ runs). Sobol indices use bootstrap confidence intervals and are
recomputed at increasing $N$ for a convergence check. The emulator mean is
smooth, so indices describe the learnable signal; its leave-one-out $R^2$ is reported.
Human factors use the Stage 4 posterior 5-95% range for identified parameters and the
prior range otherwise; AV and incident ranges are ASSUMPTIONS (SOURCE: TODO).
"""
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analyze
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import morris as morris_sample
from SALib.sample import sobol as sobol_sample
from scipy.stats import qmc

from config import BUDGETS, ScenarioConfig
from emulator import GP
from optimize import Evaluator, Lattice, anneal, load_theta
from pipeline import objective, replication_seeds, run_many
from validate_human import mean_interval

CFG = ScenarioConfig()
DPI = 200
HUMAN = ("human_v0_kmh", "human_time_headway_s", "human_max_acceleration",
         "human_comfortable_deceleration", "human_sigma")
CONTROLS = ("av_share", "speed_cap", "ramp_meter")
OUTPUTS = ("speed_kmh", "flow_veh_per_h", "travel_time_s", "near_miss_per_1000",
           "hard_braking_per_1000", "net_benefit_J")
BASE_SHARE = 0.5  # ASSUMPTION: share used for the one-at-a-time base point
SECONDS = {"human_v0_kmh": "km/h", "human_time_headway_s": "s"}


def factor_ranges(stage4_dir):
    """Factor ranges: posterior 5-95% for identified human parameters, prior otherwise."""
    ranges = dict(CFG.sensitivity.factor_ranges)
    prior = CFG.calibration.prior_bounds
    path = Path(stage4_dir) / "posterior_summary.csv"
    table = pd.read_csv(path).set_index("parameter") if path.exists() else None
    for name in HUMAN:
        if table is not None and bool(table.loc[name, "constrained"]):
            ranges[name] = (float(table.loc[name, "q05"]), float(table.loc[name, "q95"]))
        else:
            ranges[name] = prior[name]
    return ranges


def split(x):
    """Flat factor dict -> (theta, policy) for run_pipeline."""
    theta = {k: v for k, v in x.items() if k not in CONTROLS}
    policy = {"av_share": x["av_share"], "speed_cap_kmh": x["speed_cap"],
              "ramp_meter_veh_per_h": x["ramp_meter"]}
    return theta, policy


def base_point(ranges, theta_base):
    x = {k: float(np.mean(v)) for k, v in ranges.items()}
    x.update({"av_share": BASE_SHARE, "speed_cap": ranges["speed_cap"][1],
              "ramp_meter": ranges["ramp_meter"][1], "demand_scale": 1.0, "demand_cv": 0.0,
              "incident_rate": 0.0, "phantom_rate": CFG.pipeline.phantom_rate_per_av_hour,
              "phantom_depth": CFG.pipeline.phantom_depth_mean_mps2,
              "av_time_headway_s": CFG.av.time_headway_s, "av_max_acceleration": CFG.av.max_acceleration_mps2,
              "av_comfortable_deceleration": CFG.av.comfortable_deceleration_mps2})
    x.update({k: theta_base[k] for k in HUMAN if k in theta_base})
    return x


def paired(points, seeds):
    """Run each factor point as (AV scenario, all-human counterfactual) on common seeds."""
    jobs = []
    for x in points:
        theta, policy = split(x)
        for s in seeds:
            jobs += [(theta, policy, s, None), (theta, {**policy, "av_share": 0.0}, s, None)]
    results = run_many(jobs)
    out, k = [], 0
    for _ in points:
        rows = []
        for _ in seeds:
            av, base = results[k], results[k + 1]
            k += 2
            n = av["admitted"]
            rows.append({"speed_kmh": av["speed_kmh"], "flow_veh_per_h": av["flow_veh_per_h"],
                         "travel_time_s": av["travel_time_s"],
                         "near_miss_per_1000": 1000 * av["critical_episodes"] / n,
                         "hard_braking_per_1000": 1000 * av["hard_braking"] / n,
                         "net_benefit_J": objective(av) - objective(base),
                         "net_time_s": av["travel_time_s"] - base["travel_time_s"],
                         "episodes": av["critical_episodes"], "admitted": n})
        out.append(pd.DataFrame(rows))
    return out


def tornado(ranges, x0, budget, output):
    seeds = replication_seeds(budget.oat_replications, CFG.pipeline.seed_sensitivity + 5000)
    points, labels = [x0], ["base"]
    for name, (lo, hi) in ranges.items():
        for tag, value in (("low", lo), ("high", hi)):
            points.append({**x0, name: value}); labels.append((name, tag))
    frames = paired(points, seeds)
    base = frames[0].net_benefit_J.mean()
    rows = []
    for name in ranges:
        low = frames[labels.index((name, "low"))].net_benefit_J.mean()
        high = frames[labels.index((name, "high"))].net_benefit_J.mean()
        rows.append({"factor": name, "low_value": ranges[name][0], "high_value": ranges[name][1],
                     "delta_J_low": low, "delta_J_high": high, "swing": abs(high - low)})
    table = pd.DataFrame(rows).sort_values("swing", ascending=False)
    table.to_csv(output / "oat_tornado.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    order = table.iloc[::-1]
    ax.barh(order.factor, order.delta_J_low - base, left=base, alpha=0.7, label="Factor at low end")
    ax.barh(order.factor, order.delta_J_high - base, left=base, alpha=0.7, label="Factor at high end")
    ax.axvline(base, color="black"); ax.axvline(0, color="gray", linestyle=":")
    ax.set_xlabel(f"Net benefit of {BASE_SHARE:.0%} AVs, $\\Delta J$ (s; negative = AVs help)")
    ax.set_title(f"One-at-a-time tornado (base $\\Delta J$={base:.1f} s, {len(seeds)} paired seeds)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(output / "tornado.png", dpi=DPI); plt.close(fig)
    return table


def design_and_emulate(ranges, budget, output):
    names = list(ranges)
    n = budget.gsa_design
    unit = qmc.Sobol(d=len(names), scramble=True, seed=CFG.root_seed % 2**31 + 7).random(n)
    X = qmc.scale(unit, [ranges[k][0] for k in names], [ranges[k][1] for k in names])
    seeds = replication_seeds(n, CFG.pipeline.seed_sensitivity)
    points = [dict(zip(names, row)) for row in X]
    frames = []
    # one paired seed per design point (independent seeds across points)
    jobs_frames = []
    for i, point in enumerate(points):
        jobs_frames.append((point, seeds[i]))
    results = run_many([(split(p)[0], split(p)[1], s, None) for p, s in jobs_frames]
                       + [(split(p)[0], {**split(p)[1], "av_share": 0.0}, s, None) for p, s in jobs_frames])
    av, base = results[:n], results[n:]
    Y = pd.DataFrame({
        "speed_kmh": [r["speed_kmh"] for r in av], "flow_veh_per_h": [r["flow_veh_per_h"] for r in av],
        "travel_time_s": [r["travel_time_s"] for r in av],
        "near_miss_per_1000": [1000 * r["critical_episodes"] / r["admitted"] for r in av],
        "hard_braking_per_1000": [1000 * r["hard_braking"] / r["admitted"] for r in av],
        "net_benefit_J": [objective(a) - objective(b) for a, b in zip(av, base)]})
    pd.concat([pd.DataFrame(X, columns=names), Y], axis=1).to_csv(output / "design_runs.csv", index=False)
    bounds = [ranges[k] for k in names]
    gps = {o: GP(bounds).fit(X, Y[o].to_numpy()) for o in OUTPUTS}
    quality = pd.DataFrame({"output": OUTPUTS, "loo_r2": [gps[o].loo_r2() for o in OUTPUTS],
                            "noise_fraction": [gps[o].noise_fraction() for o in OUTPUTS]})
    quality.to_csv(output / "gsa_emulator_quality.csv", index=False)
    print(quality.round(2).to_string(index=False))
    return names, bounds, gps, quality


def predict_chunks(gp, X, chunk=2000):
    return np.concatenate([gp.predict(X[i:i + chunk])[0] for i in range(0, len(X), chunk)])


def morris_study(names, bounds, gps, budget, output):
    problem = {"num_vars": len(names), "names": names, "bounds": [list(b) for b in bounds]}
    X = morris_sample.sample(problem, CFG.sensitivity.morris_trajectories, num_levels=4,
                             seed=CFG.root_seed % 2**31)
    rows = []
    for o in OUTPUTS:
        res = morris_analyze.analyze(problem, X, predict_chunks(gps[o], X), num_levels=4,
                                     seed=CFG.root_seed % 2**31)
        rows += [{"output": o, "factor": f, "mu_star": m, "mu_star_conf": c, "sigma": s}
                 for f, m, c, s in zip(res["names"], res["mu_star"], res["mu_star_conf"], res["sigma"])]
    table = pd.DataFrame(rows)
    table.to_csv(output / "morris.csv", index=False)
    return table


def sobol_indices(problem, gp, n):
    X = sobol_sample.sample(problem, n, calc_second_order=False, seed=CFG.root_seed % 2**31)
    Y = predict_chunks(gp, X)
    res = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                                num_resamples=CFG.sensitivity.bootstrap_resamples, conf_level=0.95,
                                seed=CFG.root_seed % 2**31)
    return pd.DataFrame({"factor": problem["names"], "S1": res["S1"], "S1_conf": res["S1_conf"],
                         "ST": res["ST"], "ST_conf": res["ST_conf"]})


def sobol_study(names, bounds, gps, budget, output):
    problem = {"num_vars": len(names), "names": names, "bounds": [list(b) for b in bounds]}
    tables = {}
    for o in OUTPUTS:
        t = sobol_indices(problem, gps[o], budget.sobol_base_n)
        t.insert(0, "output", o)
        tables[o] = t
    full = pd.concat(tables.values())
    full.to_csv(output / "sobol_indices.csv", index=False)
    target = tables["net_benefit_J"].sort_values("ST", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(target))[::-1]
    ax.barh(y + 0.2, target.ST, 0.4, xerr=target.ST_conf, label="Total $S_T$", capsize=2)
    ax.barh(y - 0.2, target.S1, 0.4, xerr=target.S1_conf, label="First-order $S_1$", capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(target.factor)
    ax.set_xlabel("Sobol index of net benefit $\\Delta J$ (95% bootstrap interval)")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "sobol_net_benefit.png", dpi=DPI); plt.close(fig)
    # convergence of the leading indices with the sample size
    top = list(target.factor[:4])
    rows = []
    for n in [n for n in CFG.sensitivity.convergence_ns if n <= budget.sobol_base_n]:
        t = sobol_indices(problem, gps["net_benefit_J"], n)
        rows += [{"N": n, "factor": f, "ST": float(t.set_index("factor").loc[f, "ST"]),
                  "ST_conf": float(t.set_index("factor").loc[f, "ST_conf"])} for f in top]
    conv = pd.DataFrame(rows)
    conv.to_csv(output / "sobol_convergence.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f in top:
        c = conv[conv.factor == f]
        ax.errorbar(c.N, c.ST, yerr=c.ST_conf, marker="o", capsize=2, label=f)
    ax.set_xscale("log", base=2); ax.set_xlabel("Sobol base sample size $N$")
    ax.set_ylabel("Total index $S_T$ of net benefit"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "sobol_convergence.png", dpi=DPI); plt.close(fig)
    return target


def phase_diagram(x0, budget, output):
    shares = CFG.sensitivity.phase_shares[::max(1, len(CFG.sensitivity.phase_shares) // budget.phase_grid)]
    rates = CFG.sensitivity.phase_rates_per_hour[::max(1, len(CFG.sensitivity.phase_rates_per_hour) // budget.phase_grid)]
    seeds = replication_seeds(budget.phase_replications, CFG.pipeline.seed_sensitivity + 9000)
    points = [{**x0, "av_share": s, "phantom_rate": r} for s in shares for r in rates]
    frames = paired(points, seeds)
    rows = []
    for (s, r), f in zip([(s, r) for s in shares for r in rates], frames):
        mean, low, high = mean_interval(f.net_benefit_J, 0.95) if f.net_benefit_J.std() > 0 else (f.net_benefit_J.mean(),) * 3
        rows.append({"share": s, "phantom_rate": r, "delta_J": mean, "ci_lower": low, "ci_upper": high,
                     "delta_time_s": f.net_time_s.mean(),
                     "episodes": int(f.episodes.sum()), "admitted": int(f.admitted.sum()),
                     "verdict": "AVs help" if high < 0 else ("AVs hurt" if low > 0 else "inconclusive")})
    table = pd.DataFrame(rows)
    table.to_csv(output / "phase_diagram.csv", index=False)
    grid = table.pivot(index="share", columns="phantom_rate", values="delta_J")
    verdict = table.pivot(index="share", columns="phantom_rate", values="verdict")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    limit = np.nanmax(np.abs(grid.values))
    image = ax.imshow(grid.values, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, {"AVs help": "−", "AVs hurt": "+", "inconclusive": "·"}[verdict.values[i, j]],
                    ha="center", va="center", fontsize=14)
    ax.set_xticks(range(grid.shape[1])); ax.set_xticklabels([f"{c:g}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0])); ax.set_yticklabels([f"{r:.0%}" for r in grid.index])
    ax.set_xlabel("Phantom-braking rate (events per AV-hour, assumed)"); ax.set_ylabel("AV share")
    fig.colorbar(image, label="Net benefit $\\Delta J$ (s; red = AVs hurt, blue = help)")
    ax.set_title(f"Phase diagram: − help, + hurt (95% CI excludes 0), · inconclusive ({len(seeds)} paired seeds)")
    fig.tight_layout(); fig.savefig(output / "phase_diagram.png", dpi=DPI); plt.close(fig)
    return table


def policy_shift(top, ranges, x0, theta_base, budget, output):
    """SA-optimal (AV share, ramp metering) under low/high values of the leading assumptions."""
    lattice = Lattice(CFG.pipeline, budget.share_stride)
    cap_idx = len(lattice.caps) - 1
    free_indices = [(i, cap_idx, m) for i in range(lattice.sizes[0]) for m in range(lattice.sizes[2])]
    seeds = replication_seeds(budget.sa_replications, CFG.pipeline.seed_annealing + 3000)
    rows = []
    scenarios = [("base", None, None)] + [(f, tag, ranges[f][k]) for f in top for k, tag in enumerate(("low", "high"))]
    for factor, tag, value in scenarios:
        theta = dict(theta_base)
        theta.update({k: v for k, v in x0.items() if k not in CONTROLS and k not in HUMAN})
        if factor != "base":
            theta[factor] = value
        evaluator = Evaluator(lattice, theta, seeds)
        evaluator.prefill(free_indices)
        costs = {i: evaluator.cost(i) for i in free_indices}
        base_cost = costs[(0, cap_idx, 0)]
        rng = np.random.default_rng(CFG.root_seed + 11)
        best, best_cost = min(((anneal(evaluator, (0, 2), "geometric", budget.sa_iterations,
                                       CFG.annealing.t0_fraction * base_cost, CFG.annealing.t_end_fraction * base_cost, rng)[:2])
                               for _ in range(budget.sa_restarts)), key=lambda t: t[1])
        rows.append({"factor": factor, "level": tag, "value": value, "sa_best_share": lattice.shares[best[0]],
                     "sa_best_meter": "off" if lattice.meters[best[2]] is None else lattice.meters[best[2]],
                     "sa_best_cost": best_cost, "all_human_cost": base_cost,
                     "exhaustive_best": lattice.label(min(costs, key=costs.get))})
    table = pd.DataFrame(rows)
    table.to_csv(output / "policy_shift.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{r.factor}\n{r.level or ''}" for r in table.itertuples()]
    ax.bar(labels, table.sa_best_share * 100)
    ax.set_ylabel("SA-optimal AV share (%)"); ax.set_xlabel("Scenario (leading assumption at low/high end)")
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout(); fig.savefig(output / "policy_shift.png", dpi=DPI); plt.close(fig)
    return table


def run(output, budget, stage4_dir="figures/stage4"):
    output.mkdir(parents=True, exist_ok=False)
    theta_base = load_theta(stage4_dir)
    ranges = factor_ranges(stage4_dir)
    x0 = base_point(ranges, theta_base)
    oat = tornado(ranges, x0, budget, output)
    print("OAT (top 6):\n", oat.head(6).round(2).to_string(index=False))
    names, bounds, gps, quality = design_and_emulate(ranges, budget, output)
    morris = morris_study(names, bounds, gps, budget, output)
    sobol = sobol_study(names, bounds, gps, budget, output)
    print("Sobol net benefit (top 6):\n", sobol.head(6).round(3).to_string(index=False))
    phase = phase_diagram(x0, budget, output)
    print(phase[["share", "phantom_rate", "delta_J", "verdict"]].round(1).to_string(index=False))
    assumptions = [f for f in sobol.factor if f not in CONTROLS and f not in HUMAN]
    top = list(assumptions[:2]) if assumptions else list(sobol.factor[:2])
    shift = policy_shift(top, ranges, x0, theta_base, budget, output)
    print(shift.round(2).to_string(index=False))
    return oat, sobol, phase, shift


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage6"))
    parser.add_argument("--stage4", default="figures/stage4")
    parser.add_argument("--budget", choices=BUDGETS, default="full")
    args = parser.parse_args()
    run(args.output, BUDGETS[args.budget], args.stage4)
