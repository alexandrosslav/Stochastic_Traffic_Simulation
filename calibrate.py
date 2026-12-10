r"""Stage 4: calibrate human parameters to the workbook with Metropolis-Hastings on a GP emulator.

Method choice. The simulator likelihood is intractable and one run costs ~3 s, so
synthetic-likelihood or ABC-MCMC (thousands of runs per chain) are unaffordable. We
run the simulator on a Sobol design over the prior box, fit one Gaussian-process
emulator per observed summary, and run random-walk MH on the emulated likelihood
$$\log L(\theta)=-\tfrac12\sum_k\Big[\frac{(d_k-\mu_k(\theta))^2}{s_k^2(\theta)+\sigma_k^2}
+\log\big(s_k^2(\theta)+\sigma_k^2\big)\Big],$$
with emulator variance $s_k^2$ and an ASSUMED relative discrepancy $\sigma_k=0.1\,|d_k|$
(the workbook has hourly means only, no variances). Priors are uniform boxes.
Data = flow and speed of the *assumed* mainline detector at four hours. The same flows
set the simulated demand, so flow is not independent evidence. AV parameters and
phantom braking are not calibrated here (no AV data): they enter only as prior ranges.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc

from config import BUDGETS, ScenarioConfig
from demand import MAINLINE_DETECTOR, load_workbook_profiles
from emulator import GP
from pipeline import objective, replication_seeds, run_many

CFG = ScenarioConfig()
DPI = 200
KINDS = ("flow_veh_per_h", "speed_kmh")


def data_vector(profiles, hours):
    prof = profiles[MAINLINE_DETECTOR]
    return np.array([x for h in hours for x in (prof.intensity_per_hour[h], prof.speed_kmh[h])])


def outputs(results_by_hour, hours):
    return np.array([[r[k] for h in hours for r, k in ((results_by_hour[h], KINDS[0]), (results_by_hour[h], KINDS[1]))]
                     for results_by_hour in [results_by_hour]][0])


def fit_emulators(budget, names, bounds):
    cal = CFG.calibration
    n = budget.calibration_design
    unit = qmc.Sobol(d=len(names), scramble=True, seed=CFG.root_seed % 2**31).random(n)
    design = qmc.scale(unit, [b[0] for b in bounds], [b[1] for b in bounds])
    seeds = replication_seeds(n, CFG.pipeline.seed_calibration)
    jobs = [(dict(zip(names, row)), {}, seeds[i], h) for i, row in enumerate(design) for h in cal.hours]
    results = run_many(jobs)
    Y = np.array([[r[k] for k in KINDS] for r in results]).reshape(n, len(cal.hours) * 2)
    gps = [GP(bounds).fit(design, Y[:, j]) for j in range(Y.shape[1])]
    return gps, design, Y


def log_posterior(U, gps, data, rel):
    inside = np.all((U >= 0) & (U <= 1), axis=1)
    out = np.full(len(U), -np.inf)
    if not inside.any():
        return out
    theta = gps[0].lo + U[inside] * (gps[0].hi - gps[0].lo)
    ll = np.zeros(len(theta))
    for k, gp in enumerate(gps):
        mean, var = gp.predict(theta)
        total = var + (rel * abs(data[k])) ** 2
        ll += -0.5 * ((data[k] - mean) ** 2 / total + np.log(total))
    out[inside] = ll
    return out


TARGET_ACCEPTANCE = 0.25  # ASSUMPTION: standard random-walk target during the pilot
ADAPT_EVERY = 25  # iterations between scale updates (pilot only; fixed afterwards)


def run_mh(gps, data, rng, iterations, pilot, burn, rel, chains, d):
    """Random-walk MH, several chains; proposal scale adapted only during the pilot."""
    U = rng.uniform(size=(chains, d))
    lp = log_posterior(U, gps, data, rel)
    cov, scale = np.eye(d), 0.1
    samples, window = [], []
    accepts = np.zeros(chains)
    for it in range(iterations):
        if it == pilot // 2:
            parts = np.array(samples)[len(samples) // 2:]
            cov = np.mean([np.cov(parts[:, c].T) for c in range(chains)], axis=0) + 1e-6 * np.eye(d)
            cov, scale = cov / np.trace(cov) * d, 0.5
        proposal = U + scale * rng.multivariate_normal(np.zeros(d), cov, size=chains)
        lp_new = log_posterior(proposal, gps, data, rel)
        accept = np.log(rng.uniform(size=chains)) < lp_new - lp
        U[accept], lp[accept] = proposal[accept], lp_new[accept]
        if it < pilot:
            window.append(accept.mean())
            if len(window) == ADAPT_EVERY:
                scale *= np.exp(np.mean(window) - TARGET_ACCEPTANCE)
                window = []
        else:
            accepts += accept
        samples.append(U.copy())
    return np.array(samples)[burn:], accepts / max(iterations - pilot, 1)


def split_rhat(x):
    """Split R-hat for draws x of shape (n, chains)."""
    n = x.shape[0] // 2 * 2
    halves = np.concatenate([x[: n // 2], x[n // 2: n]], axis=1)
    w = halves.var(axis=0, ddof=1).mean()
    b = (n // 2) * halves.mean(axis=0).var(ddof=1)
    return float(np.sqrt(((n // 2 - 1) / (n // 2) * w + b / (n // 2)) / w))


def autocorr(x, max_lag):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return acf / acf[0] if acf[0] > 0 else np.zeros_like(acf)


def ess(x):
    """ESS for draws (n, chains): Geyer initial positive sequence on the chain-averaged ACF."""
    n, chains = x.shape
    rho = np.mean([autocorr(x[:, c], n // 3) for c in range(chains)], axis=0)
    total = 0.0
    for t in range(1, len(rho) - 1, 2):
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        total += pair
    return float(n * chains / (1 + 2 * total))


def summarise(chain, lo, hi, names, prior_sd, truth=None, cfg=None):
    theta = lo + chain.reshape(-1, chain.shape[-1]) * (hi - lo)
    rows = []
    for j, name in enumerate(names):
        q = np.quantile(theta[:, j], [0.05, 0.5, 0.95])
        row = {"parameter": name, "mean": theta[:, j].mean(), "sd": theta[:, j].std(),
               "q05": q[0], "q50": q[1], "q95": q[2], "prior_sd": prior_sd[j],
               "sd_ratio": theta[:, j].std() / prior_sd[j],
               "constrained": theta[:, j].std() / prior_sd[j] < (cfg or CFG.calibration).constrained_ratio,
               "rhat": split_rhat(lo[j] + chain[:, :, j] * (hi[j] - lo[j])),
               "ess": ess(chain[:, :, j])}
        if truth is not None:
            row["truth"] = truth[j]
            row["covered_90"] = bool(q[0] <= truth[j] <= q[2])
        rows.append(row)
    return pd.DataFrame(rows), theta


def plot_diagnostics(chain, lo, hi, names, theta, acceptance, output):
    d = len(names)
    fig, axes = plt.subplots(d, 1, figsize=(9, 2 * d), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(lo[j] + chain[:, :, j] * (hi[j] - lo[j]), linewidth=0.4)
        ax.set_ylabel(names[j].replace("human_", ""), fontsize=7)
    axes[-1].set_xlabel("Iteration after burn-in")
    fig.suptitle(f"Trace plots; acceptance rates {np.round(acceptance, 2)}")
    fig.tight_layout(); fig.savefig(output / "trace_plots.png", dpi=DPI); plt.close(fig)

    fig, axes = plt.subplots(1, d, figsize=(3 * d, 3), sharey=True)
    for j, ax in enumerate(axes):
        ax.plot(autocorr(chain[:, 0, j], 100))
        ax.set_title(names[j].replace("human_", ""), fontsize=8)
        ax.set_xlabel("Lag (iterations)")
    axes[0].set_ylabel("Autocorrelation (chain 1)")
    fig.tight_layout(); fig.savefig(output / "autocorrelation.png", dpi=DPI); plt.close(fig)


def plot_posterior(theta, lo, hi, names, output, filename, truth=None, title=""):
    d = len(names)
    fig, axes = plt.subplots(1, d, figsize=(3 * d, 3.2))
    for j, ax in enumerate(axes):
        ax.hist(theta[:, j], bins=30, density=True, alpha=0.7, label="Posterior")
        ax.hlines(1 / (hi[j] - lo[j]), lo[j], hi[j], color="red", label="Prior")
        if truth is not None:
            ax.axvline(truth[j], color="black", linestyle="--", label="Truth")
        ax.set_xlabel(names[j].replace("human_", ""), fontsize=8)
    axes[0].set_ylabel("Density"); axes[0].legend(fontsize=7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(output / filename, dpi=DPI); plt.close(fig)


def posterior_predictive(theta, names, hours, data, draws, rng, output, held_out=()):
    pick = theta[rng.choice(len(theta), draws, replace=False)]
    seeds = replication_seeds(draws, CFG.pipeline.seed_calibration + 500)
    jobs = [(dict(zip(names, row)), {}, seeds[i], h) for i, row in enumerate(pick) for h in hours]
    results = run_many(jobs)
    sim = {k: np.array([r[k] for r in results]).reshape(draws, len(hours)) for k in KINDS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k, idx, label in ((axes[0], KINDS[0], 0, "Detector flow (veh/h)"),
                              (axes[1], KINDS[1], 1, "Detector speed (km/h)")):
        ax.boxplot(sim[k], positions=range(len(hours)), widths=0.5)
        ax.plot(range(len(hours)), data[idx::2], "r*", markersize=12, label="Workbook (assumed mainline)")
        ax.set_xticks(range(len(hours))); ax.set_xticklabels([f"{h:02}:00" + (" (held out)" if h in held_out else "") for h in hours])
        ax.set_ylabel(label); ax.set_xlabel("Weekday hour")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Posterior predictive check ({draws} posterior draws, simulator runs)")
    fig.tight_layout(); fig.savefig(output / "posterior_predictive.png", dpi=DPI); plt.close(fig)
    return pd.DataFrame({f"{k}_{h}": sim[k][:, i] for k in KINDS for i, h in enumerate(hours)})


def propagate(theta, names, budget, output, rng):
    """Separate propagation of human posterior and AV prior uncertainty into delta-J."""
    sens = CFG.sensitivity.factor_ranges
    n = CFG.calibration.propagation_draws
    share = CFG.calibration.propagation_share
    median = dict(zip(names, np.median(theta, axis=0)))
    human = [dict(zip(names, theta[i])) for i in rng.choice(len(theta), n, replace=False)]
    av_names = ("av_time_headway_s", "av_max_acceleration", "av_comfortable_deceleration",
                "phantom_rate", "phantom_depth")
    av = [{**median, **{k: rng.uniform(*sens[k]) for k in av_names}} for _ in range(n)]
    seeds = replication_seeds(n, CFG.pipeline.seed_calibration + 800)
    out = {}
    for label, thetas in (("human posterior", human), ("AV prior", av)):
        jobs = [(t, {"av_share": s}, seeds[i], None) for i, t in enumerate(thetas) for s in (0.0, share)]
        res = run_many(jobs)
        out[label] = np.array([objective(res[2 * i + 1]) - objective(res[2 * i]) for i in range(n)])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot(list(out.values()), tick_labels=list(out))
    ax.axhline(0, color="gray", linestyle=":")
    ax.set_ylabel(f"Objective change at {share:.0%} AV vs all-human (s; negative = AVs help)")
    ax.set_title("Separate propagation of uncertainty sources")
    fig.tight_layout(); fig.savefig(output / "uncertainty_propagation.png", dpi=DPI); plt.close(fig)
    return pd.DataFrame(out)


def run(output, budget):
    cal = CFG.calibration
    output.mkdir(parents=True, exist_ok=False)
    names = list(cal.prior_bounds)
    bounds = list(cal.prior_bounds.values())
    lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
    prior_sd = (hi - lo) / np.sqrt(12)
    profiles = load_workbook_profiles(CFG.demand.workbook_path)
    data = data_vector(profiles, cal.hours)
    rng = np.random.default_rng(CFG.root_seed)
    gps, design, Y = fit_emulators(budget, names, bounds)
    pd.DataFrame({"output": [f"{k}_{h}" for h in cal.hours for k in KINDS],
                  "loo_r2": [g.loo_r2() for g in gps],
                  "noise_fraction": [g.noise_fraction() for g in gps]}).to_csv(
        output / "emulator_quality.csv", index=False)
    iters = budget.mcmc_iterations
    pilot, burn = min(cal.pilot, iters // 4), min(cal.burn_in, iters // 2)

    # 4b: recovery on synthetic data from the simulator at known parameters.
    truth = np.array([cal.synthetic_truth[n] for n in names])
    seeds = replication_seeds(cal.synthetic_replications, CFG.pipeline.seed_calibration + 300)
    runs = run_many([(dict(zip(names, truth)), {}, s, h) for h in cal.hours for s in seeds])
    sim = np.array([[r[k] for r in runs[i * len(seeds):(i + 1) * len(seeds)]] for i, h in enumerate(cal.hours)
                    for k in KINDS])
    synthetic = sim.mean(axis=1)
    chain, acc = run_mh(gps, synthetic, rng, iters, pilot, burn, cal.discrepancy_rel, cal.chains, len(names))
    table, theta = summarise(chain, lo, hi, names, prior_sd, truth)
    table.to_csv(output / "synthetic_recovery.csv", index=False)
    plot_posterior(theta, lo, hi, names, output, "synthetic_recovery.png", truth,
                   "Recovery test on synthetic data from the simulator")
    print("Synthetic recovery:\n", table[["parameter", "truth", "q05", "q50", "q95", "covered_90", "constrained"]].round(2).to_string(index=False))

    # 4a/4c: workbook data.
    chain, acc = run_mh(gps, data, rng, iters, pilot, burn, cal.discrepancy_rel, cal.chains, len(names))
    table, theta = summarise(chain, lo, hi, names, prior_sd)
    table["acceptance"] = acc.mean()
    table.to_csv(output / "posterior_summary.csv", index=False)
    pd.DataFrame(theta[:: cal.thin], columns=names).to_csv(output / "posterior_samples.csv", index=False)
    plot_diagnostics(chain, lo, hi, names, theta, acc, output)
    plot_posterior(theta, lo, hi, names, output, "posterior_vs_prior.png", None,
                   "Posterior vs uniform prior (workbook data)")
    print("Posterior:\n", table[["parameter", "q05", "q50", "q95", "sd_ratio", "constrained", "rhat", "ess"]].round(2).to_string(index=False))
    print("Acceptance rates:", np.round(acc, 2))
    all_hours = cal.hours + cal.holdout_hours
    ppc = posterior_predictive(theta, names, all_hours, data_vector(profiles, all_hours),
                               cal.ppc_draws, rng, output, held_out=cal.holdout_hours)
    ppc.to_csv(output / "posterior_predictive.csv", index=False)
    propagate(theta, names, budget, output, rng).to_csv(output / "uncertainty_propagation.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/stage4"))
    parser.add_argument("--budget", choices=BUDGETS, default="full")
    args = parser.parse_args()
    run(args.output, BUDGETS[args.budget])
