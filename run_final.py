"""One command to regenerate every figure/table and write the final report.

`python run_final.py --budget quick|full` runs Stages 3-6 into `figures/final_<budget>/`
(a new directory is required) and then `FINAL_REPORT.md`. Stages 1-2 diagnostics live in
their own scripts (`stage1_checks.py`, `warmup_study.py`, `entry_diagnostic.py`).
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

import calibrate
import optimize
import sensitivity
from config import BUDGETS


def assumptions_table(config_path="config.py"):
    """Every config line tagged ASSUMPTION, with a justification placeholder."""
    rows = []
    for line in Path(config_path).read_text().splitlines():
        if "ASSUMPTION" in line and "=" in line.split("#")[0]:
            code, comment = line.split("#", 1)
            name, value = code.split("=", 1)
            rows.append(f"| `{name.strip().split(':')[0]}` | {value.strip()} | "
                        f"{comment.strip()} | TODO: justification |")
    return "\n".join(["| Parameter | Value | Note | Justification |", "|---|---|---|---|", *rows])


def md(frame):
    """Minimal markdown table (avoids the optional tabulate dependency)."""
    cols = list(frame.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in frame.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *rows])


def write_report(root):
    root = Path(root)
    post = pd.read_csv(root / "stage4/posterior_summary.csv")
    syn = pd.read_csv(root / "stage4/synthetic_recovery.csv")
    opt = pd.read_csv(root / "stage5/optimisation_summary.csv").iloc[0]
    val = pd.read_csv(root / "stage5/validation_fresh_seeds.csv")
    sweep = pd.read_csv(root / "stage5/criterion_sweep.csv")
    sobol = pd.read_csv(root / "stage6/sobol_indices.csv")
    sobol = sobol[sobol.output == "net_benefit_J"].sort_values("ST", ascending=False)
    phase = pd.read_csv(root / "stage6/phase_diagram.csv")
    shift = pd.read_csv(root / "stage6/policy_shift.csv")
    quality = pd.read_csv(root / "stage6/gsa_emulator_quality.csv")
    supported = sweep[sweep.supported]
    verdict = (f"The largest AV share meeting the working criterion under the exact-Poisson rule is "
               f"{supported.share.max():.0%}." if len(supported) else
               "No AV share is supported as meeting the working criterion: the exact-Poisson upper "
               "bound exceeds 0.5 per 1,000 admitted vehicles for every share (insufficient exposure "
               "and/or observed episodes). **No safe share is claimed.**")
    counts = phase.verdict.value_counts().to_dict()
    text = f"""# Final report (exploratory; assumed AV parameters)

## Scope and recommendation
The model is a microscopic A10 weaving-section simulator with assumed, uncalibrated AV behaviour.
TTC and hard-braking counts are simulation proxies, not crashes or evidence of real-world safety.
{verdict}

Optimisation (fresh-seed validation, objective in seconds; weights are assumptions):
{md(val[['candidate', 'policy', 'paired_diff_vs_baseline', 'ci_lower', 'ci_upper']].round(2))}

Exhaustive optimum on the common-random-number lattice: **{opt.exhaustive_optimum}**; SA success rate
{opt.sa_3d_success_rate:.0%} (1-D recovery of the sweep optimum {opt.sa_1d_recovers_sweep_optimum_rate:.0%}).
A candidate is an improvement only if its paired interval excludes 0.

## What decides the verdict (Sobol total indices of net benefit)
{md(sobol[['factor', 'S1', 'ST', 'ST_conf']].head(6).round(3))}
Emulator leave-one-out R^2 (net benefit): {quality.set_index('output').loc['net_benefit_J', 'loo_r2']:.2f}.
Phase diagram verdict counts (AV share x phantom-braking rate): {counts}.
SA-optimal policy under the leading assumptions:
{md(shift[['factor', 'level', 'value', 'sa_best_share', 'sa_best_meter']])}

## Calibration (human parameters, workbook means only)
{md(post[['parameter', 'q05', 'q50', 'q95', 'constrained', 'rhat']].round(2))}
Synthetic-recovery coverage at 90%: {int(syn.covered_90.sum())}/{len(syn)}. The 17:00 hour is held out because its
speed is below anything the simulator produces. AV parameters and phantom braking are NOT calibrated.

## Limitations
- Finite-horizon runs from an empty road; the default adaptive entry rule limits inflow (Stage 1) and is unchanged pending your decision.
- The detector mapping is an assumption and observed flows also set the simulated demand (no independent validation).
- Breakdown (speed < 50 km/h for 300 s) never occurs in these runs, so its penalty is inactive.
- Sobol indices describe an emulator of noisy paired runs; check the R^2 above.

## Assumed parameters (value and justification placeholders)
{assumptions_table()}
"""
    (root / "FINAL_REPORT.md").write_text(text)
    return root / "FINAL_REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=BUDGETS, default="quick")
    parser.add_argument("--report-only", type=Path, default=None, help="rebuild the report from a finished run")
    args = parser.parse_args()
    if args.report_only:
        print(write_report(args.report_only))
        return
    root = Path("figures") / f"final_{args.budget}"
    if root.exists():
        parser.error(f"output already exists; choose another budget or remove {root}")
    root.mkdir(parents=True)
    budget = BUDGETS[args.budget]
    subprocess.run([sys.executable, "run_stage3.py", "--output", str(root / "stage3")], check=True)
    calibrate.run(root / "stage4", budget)
    optimize.run(root / "stage5", budget, str(root / "stage4"))
    sensitivity.run(root / "stage6", budget, str(root / "stage4"))
    print(write_report(root))


if __name__ == "__main__":
    main()
