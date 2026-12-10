r"""Stage 5: simulated annealing over (AV share, upstream speed cap, ramp-metering rate).

Controls (justified): the AV share is the policy of interest; an upstream speed cap
acts on the free-flow speed (a standard variable-speed-limit lever) and ramp metering
limits the ramp release rate to relieve the merge, which Stage 1 showed to be the
conflict point. Both are available in the model without changing default behaviour.

Metropolis acceptance of a neighbour with cost change $\Delta$ at temperature $T_k$:
$P=\min(1,e^{-\Delta/T_k})$. Schedules: geometric $T_k=T_0(T_e/T_0)^{k/(n-1)}$ and linear
$T_k=T_0+(T_e-T_0)k/(n-1)$. Every candidate is evaluated on the same seeds (common
random numbers), so cost differences are not driven by sampling noise. The lattice is
small enough to be evaluated exhaustively once (in parallel), which gives the exact
optimum that SA, the sweep and the coarse grid are judged against; the number of
*distinct* policies SA visits is reported as its cost.
"""
import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BUDGETS, ScenarioConfig
from pipeline import (
    meets_criterion, objective, poisson_upper_bound, replication_seeds, run_many,
)
from validate_human import mean_interval

CFG = ScenarioConfig()
DPI = 200


def load_theta(stage4_dir):
    """Posterior medians of the human parameters (defaults if Stage 4 is not available)."""
    path = Path(stage4_dir) / "posterior_summary.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return dict(zip(table.parameter, table.q50))


class Lattice:
    def __init__(self, cfg, stride=1):
        self.shares = cfg.share_levels[::stride]
        self.caps = cfg.speed_cap_levels_kmh
        self.meters = cfg.meter_levels_veh_per_h
        self.sizes = (len(self.shares), len(self.caps), len(self.meters))
        self.baseline = (0, len(self.caps) - 1, 0)  # all human, non-binding cap, no metering

    def policy(self, idx):
        cap, meter = self.caps[idx[1]], self.meters[idx[2]]
        return {"av_share": self.shares[idx[0]],
                "speed_cap_kmh": None if idx[1] == len(self.caps) - 1 else cap,
                "ramp_meter_veh_per_h": meter}

    def label(self, idx):
        p = self.policy(idx)
        return (f"share {p['av_share']:.0%}, cap {self.caps[idx[1]]:g} km/h, "
                f"meter {'off' if p['ramp_meter_veh_per_h'] is None else format(p['ramp_meter_veh_per_h'], 'g')}")

    def all(self):
        return list(product(*(range(n) for n in self.sizes)))


class Evaluator:
    """Cached policy evaluation on fixed seeds (common random numbers)."""

    def __init__(self, lattice, theta, seeds):
        self.lattice, self.theta, self.seeds, self.cache = lattice, theta, seeds, {}

    def prefill(self, indices):
        todo = [i for i in indices if i not in self.cache]
        jobs = [(self.theta, self.lattice.policy(i), s, None) for i in todo for s in self.seeds]
        results = run_many(jobs)
        for k, idx in enumerate(todo):
            self.cache[idx] = results[k * len(self.seeds):(k + 1) * len(self.seeds)]

    def runs(self, idx):
        if idx not in self.cache:
            self.prefill([idx])
        return self.cache[idx]

    def cost(self, idx):
        return float(np.mean([objective(r) for r in self.runs(idx)]))


def anneal(evaluator, free, schedule, iterations, t0, t_end, rng):
    """SA on the lattice; `free` lists the decision dimensions that may change."""
    lattice = evaluator.lattice
    state = list(lattice.baseline)
    for d in free:
        state[d] = int(rng.integers(lattice.sizes[d]))
    state = tuple(state)
    cost = evaluator.cost(state)
    best, best_cost = state, cost
    visited, history = {state}, []
    accepted = 0
    for k in range(iterations):
        frac = k / max(iterations - 1, 1)
        temp = t0 * (t_end / t0) ** frac if schedule == "geometric" else t0 + (t_end - t0) * frac
        d = int(rng.choice(free))
        step = int(rng.choice((-1, 1)))
        new = list(state)
        new[d] = min(max(new[d] + step, 0), lattice.sizes[d] - 1)
        new = tuple(new)
        new_cost = evaluator.cost(new)
        visited.add(new)
        if new_cost <= cost or rng.random() < np.exp(-(new_cost - cost) / temp):
            state, cost = new, new_cost
            accepted += 1
        if cost < best_cost:
            best, best_cost = state, cost
        history.append({"iteration": k, "temperature": temp, "current": cost, "best": best_cost,
                        "acceptance_rate": accepted / (k + 1)})
    return best, best_cost, len(visited), pd.DataFrame(history)


def run_sa_study(evaluator, free, restarts, iterations, t0, t_end, rng, schedules):
    rows, traces = [], {}
    for schedule in schedules:
        for r in range(restarts):
            best, cost, distinct, history = anneal(evaluator, free, schedule, iterations, t0, t_end, rng)
            rows.append({"schedule": schedule, "restart": r, "best_index": best, "best_cost": cost,
                         "distinct_policies": distinct})
            traces.setdefault(schedule, []).append(history)
    return pd.DataFrame(rows), traces


def plot_traces(traces, output):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for schedule, histories in traces.items():
        for ax, column, label in zip(axes, ("best", "temperature", "acceptance_rate"),
                                     ("Best-so-far cost (s)", "Temperature (s)", "Cumulative acceptance rate")):
            stack = np.array([h[column] for h in histories])
            ax.plot(stack.mean(axis=0), label=f"{schedule} (mean of {len(histories)} restarts)")
            if column == "best":
                ax.fill_between(range(stack.shape[1]), stack.min(0), stack.max(0), alpha=0.15)
            ax.set_ylabel(label)
    axes[-1].set_xlabel("SA iteration")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "sa_traces.png", dpi=DPI); plt.close(fig)


def validate(lattice, theta, candidates, budget, output):
    """Candidates on fresh seeds (common random numbers), paired against the all-human baseline."""
    seeds = replication_seeds(budget.validation_replications, CFG.pipeline.seed_validation)
    names = {"all-human baseline": lattice.baseline, **candidates}
    jobs = [(theta, lattice.policy(i), s, None) for i in names.values() for s in seeds]
    results = run_many(jobs)
    n = len(seeds)
    costs = {k: np.array([objective(r) for r in results[j * n:(j + 1) * n]]) for j, k in enumerate(names)}
    rows = []
    for name, idx in names.items():
        runs = results[list(names).index(name) * n:(list(names).index(name) + 1) * n]
        diff = costs[name] - costs["all-human baseline"]
        mean, low, high = mean_interval(diff, CFG.human_validation.confidence) if np.ptp(diff) > 0 else (0.0, 0.0, 0.0)
        ok, rate, bound, exposure = meets_criterion(runs)
        rows.append({"candidate": name, "policy": lattice.label(idx), "mean_cost": costs[name].mean(),
                     "paired_diff_vs_baseline": mean, "ci_lower": low, "ci_upper": high,
                     "near_miss_rate_per_1000": rate, "near_miss_upper_bound": bound,
                     "exposure_thousand_admitted": exposure, "meets_working_criterion": ok})
    table = pd.DataFrame(rows)
    table.to_csv(output / "validation_fresh_seeds.csv", index=False)
    return table


def share_sweep(lattice, theta, budget, output):
    """1-D sweep over AV share (controls at baseline) on fresh seeds with the Poisson decision rule."""
    seeds = replication_seeds(budget.validation_replications, CFG.pipeline.seed_validation + 100)
    shares = range(lattice.sizes[0])
    jobs = [(theta, lattice.policy((i, lattice.baseline[1], lattice.baseline[2])), s, None)
            for i in shares for s in seeds]
    results = run_many(jobs)
    n = len(seeds)
    rows = []
    for i in shares:
        runs = results[i * n:(i + 1) * n]
        ok, rate, bound, exposure = meets_criterion(runs)
        costs = [objective(r) for r in runs]
        rows.append({"share": lattice.shares[i], "mean_cost": np.mean(costs),
                     "cost_sd": np.std(costs, ddof=1), "episodes": sum(r["critical_episodes"] for r in runs),
                     "rate_per_1000": rate, "upper_bound": bound, "exposure_thousand": exposure,
                     "supported": ok, "hard_braking_per_1000": 1000 * sum(r["hard_braking"] for r in runs) / (exposure * 1000),
                     "min_ttc_s": min(r["min_ttc_s"] for r in runs)})
    table = pd.DataFrame(rows)
    table.to_csv(output / "criterion_sweep.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].errorbar(table.share * 100, table.mean_cost, yerr=table.cost_sd / np.sqrt(n) * 1.96, fmt="o-", capsize=3)
    axes[0].set_xlabel("Assumed AV share (%)"); axes[0].set_ylabel("Mean objective (s), approx. 95% band")
    axes[1].plot(table.share * 100, table.rate_per_1000, "o-", label="Observed rate")
    axes[1].plot(table.share * 100, table.upper_bound, "s--", label=f"{CFG.pipeline.ucb_confidence:.0%} upper bound")
    axes[1].axhline(CFG.pipeline.near_miss_limit_per_1000, color="red", linestyle=":", label="Working limit 0.5")
    axes[1].set_xlabel("Assumed AV share (%)"); axes[1].set_ylabel("Critical TTC episodes per 1,000 admitted")
    axes[1].legend(fontsize=8)
    fig.suptitle("AV-share sweep on fresh seeds (controls at baseline; assumed AV parameters)")
    fig.tight_layout(); fig.savefig(output / "share_sweep.png", dpi=DPI); plt.close(fig)
    return table


def run(output, budget, stage4_dir="figures/stage4"):
    output.mkdir(parents=True, exist_ok=False)
    cfg = CFG.annealing
    theta = load_theta(stage4_dir)
    lattice = Lattice(CFG.pipeline, budget.share_stride)
    seeds = replication_seeds(budget.sa_replications, CFG.pipeline.seed_annealing)
    ev = Evaluator(lattice, theta, seeds)
    ev.prefill(lattice.all())  # exhaustive reference, one parallel batch (CRN seeds)
    costs = {i: ev.cost(i) for i in lattice.all()}
    optimum = min(costs, key=costs.get)
    baseline_cost = costs[lattice.baseline]
    t0, t_end = cfg.t0_fraction * baseline_cost, cfg.t_end_fraction * baseline_cost
    rng = np.random.default_rng(CFG.root_seed + 5)

    sa, traces = run_sa_study(ev, (0, 1, 2), budget.sa_restarts * 3, budget.sa_iterations, t0, t_end, rng, cfg.schedules)
    sa["reached_exhaustive_optimum"] = sa.best_cost <= costs[optimum] + 1e-9
    sa["gap_to_optimum_s"] = sa.best_cost - costs[optimum]
    sa.to_csv(output / "sa_restarts.csv", index=False)
    plot_traces(traces, output)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([sa[sa.schedule == s].best_cost for s in cfg.schedules], tick_labels=cfg.schedules)
    ax.axhline(costs[optimum], color="red", linestyle="--", label="Exhaustive optimum")
    ax.axhline(baseline_cost, color="gray", linestyle=":", label="All-human baseline")
    ax.set_ylabel("Final best cost (s)"); ax.set_xlabel("Cooling schedule"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "sa_final_costs.png", dpi=DPI); plt.close(fig)

    # 1-D case: only the AV share is free.
    sa1, _ = run_sa_study(ev, (0,), budget.sa_restarts * 3, budget.sa_iterations, t0, t_end, rng, cfg.schedules)
    sweep_costs = {i: costs[(i, lattice.baseline[1], lattice.baseline[2])] for i in range(lattice.sizes[0])}
    sweep_opt = min(sweep_costs, key=sweep_costs.get)
    one_d = float((sa1.best_index.map(lambda b: b[0]) == sweep_opt).mean())
    coarse = [i for i in lattice.all() if lattice.shares[i[0]] in cfg.coarse_share_levels]
    coarse_opt = min(coarse, key=costs.get)
    best_sa = sa.loc[sa.best_cost.idxmin(), "best_index"]

    summary = pd.DataFrame([{
        "lattice_points": len(costs), "baseline_cost": baseline_cost,
        "exhaustive_optimum": lattice.label(optimum), "exhaustive_cost": costs[optimum],
        "sweep_optimum": lattice.label((sweep_opt, lattice.baseline[1], lattice.baseline[2])),
        "sweep_cost": sweep_costs[sweep_opt], "coarse_grid_optimum": lattice.label(coarse_opt),
        "coarse_grid_cost": costs[coarse_opt], "coarse_grid_points": len(coarse),
        "sa_best": lattice.label(best_sa), "sa_best_cost": costs[best_sa],
        "sa_3d_success_rate": float(sa.reached_exhaustive_optimum.mean()),
        "sa_1d_recovers_sweep_optimum_rate": one_d,
        "sa_median_distinct_policies": float(sa.distinct_policies.median()),
    }])
    summary.to_csv(output / "optimisation_summary.csv", index=False)
    print(summary.T.to_string(header=False))
    rows = [{"share": lattice.shares[i[0]], "cap": lattice.caps[i[1]],
             "meter": -1 if lattice.meters[i[2]] is None else lattice.meters[i[2]], "cost": c}
            for i, c in costs.items()]
    pd.DataFrame(rows).to_csv(output / "lattice_costs.csv", index=False)

    best_per_control = pd.DataFrame(rows).groupby(["cap", "meter"]).cost.min().unstack()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    image = ax.imshow(best_per_control.values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(best_per_control.shape[1]))
    ax.set_xticklabels(["off" if m < 0 else f"{m:g}" for m in best_per_control.columns])
    ax.set_yticks(range(best_per_control.shape[0])); ax.set_yticklabels([f"{c:g}" for c in best_per_control.index])
    ax.set_xlabel("Ramp-metering release rate (veh/h)"); ax.set_ylabel("Speed cap (km/h)")
    fig.colorbar(image, label="Best cost over AV share (s)")
    fig.tight_layout(); fig.savefig(output / "control_grid.png", dpi=DPI); plt.close(fig)

    candidates = {"1-D sweep optimum": (sweep_opt, lattice.baseline[1], lattice.baseline[2]),
                  "coarse-grid optimum": coarse_opt, "SA best": best_sa, "exhaustive optimum": optimum}
    table = validate(lattice, theta, candidates, budget, output)
    print(table[["candidate", "policy", "mean_cost", "paired_diff_vs_baseline", "ci_lower", "ci_upper",
                 "near_miss_upper_bound", "meets_working_criterion"]].round(2).to_string(index=False))
    sweep = share_sweep(lattice, theta, budget, output)
    print(sweep[["share", "episodes", "rate_per_1000", "upper_bound", "supported", "hard_braking_per_1000"]].round(2).to_string(index=False))
    return summary, sweep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage5"))
    parser.add_argument("--stage4", default="figures/stage4")
    parser.add_argument("--budget", choices=BUDGETS, default="full")
    args = parser.parse_args()
    run(args.output, BUDGETS[args.budget], args.stage4)
