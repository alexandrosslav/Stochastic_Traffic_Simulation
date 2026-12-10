# Stochastic Traffic Simulation

## Modules

- `models.py`: Highway geometry, vehicle characteristics and simulation parameters.
- `traffic.py`: Stochastic arrivals, vehicle generation, waiting queues and departures.
- `idm.py`: Intelligent Driver Model (IDM) for vehicle acceleration and braking.
- `lane_changing.py`: Lane-changing decisions, gap acceptance, active merging and cooperative behaviour.
- `simulation.py`: Vehicle movement, main simulation loop and data collection.
- `monte_carlo.py`: Parallel independent replications and compact summary metrics.
- `run_monte_carlo.py`: Command-line entry point for batch replications.
- `visualization.py`: Traffic animations and rolling averages.
- `sde.py`, `demand_sde.py`, `levy.py`, `shockwave.py`, `run_stage3.py`: Stage 3 stochastic processes and experiments.
- `capacity.py`, `stage1_checks.py`, `warmup_study.py`, `entry_diagnostic.py`: Stage 1 capacity theory, workbook identity, warm-up and entry diagnostics.
- `experiment.ipynb`: Experiment configurations, simulation runs and animation.
- `experiment_pipeline.ipynb`: Replication-level statistical analysis, scenario tests and Morris sensitivity screening.

## Setup

Install the dependencies:

`pip install -r requirements.txt`

Run `python run_all.py` to inspect the workbook, run the current tests and run
one 10-minute constant-demand baseline simulation. This is not yet the full
calibrated pipeline.

To run with the workbook's weekday hourly profile instead, use for example:

`python run_all.py --mode profile --start-hour 8 --hours 1 --duration 600`

`--start-hour` is 0–23; `--hours` sets the profile window, and `--duration`
sets the simulated seconds within it (by default the whole window). Hourly
intensity is assumed constant within each hour, and the same weekday profile
is assumed to repeat after midnight. The workbook's `0101hrr0197ra` block is
assumed to represent mainline demand and `0100vwb0199ra` ramp demand; their
geographic correspondence to the model still needs verification. The loader
also reads their hourly speeds, assumed to be in km/h. The measured flows are
used here as demand proxies, not as independently validated arrival rates.
The workbook overview provides coordinates for both identifiers, but does
not label either of these two measured blocks as mainline or ramp.

The run also writes `figures/detector_metrics.png` (200 dpi). Set the detector
position with `--detector-x` in metres; the assumed default is 450 m. Detector
flow and speed use crossings, with a crossing during a lane change assigned to
the vehicle's original lane until that change completes. Empty intervals have
unknown speed and interrupt the provisional breakdown criterion. Breakdown is
assumed to mean consecutive observed interval speeds below 50 km/h for at least
300 seconds; it is not evidence of real-world safety. The queue plot covers
boundary waiting queues, not vehicles in a physical upstream queue. Completed
travel times include boundary waiting; unfinished trips are right-censored and
reported separately rather than being included as completed travel times.

Near-miss episodes are counted when a following vehicle's TTC to a lane leader
enters each threshold; repeated time steps in the same episode count once.
The critical threshold is TTC ≤ 1.5 s, following
[Brow (1994)](https://doi.org/10.1139/l94-001); 3 s and 5 s are exploratory
assumptions. Brow's conflict classification also considered an observer's
assessment of collision risk, which this simulator does not model. Applying
the threshold to simulated A10 vehicle following is therefore a scenario
choice, not validation of the model. Rates use admitted vehicles as the denominator, including trips
still in progress at the end, so the short-run exposure is incomplete. Hard
braking is an assumed deceleration of at least 4 m/s². Position clamping
prevents overlaps in the model; these metrics are proxies, not crash counts or
proof of real-world safety. The user-selected exploratory limit is 0.5 critical
episodes per 1,000 admitted vehicles; it is not a validated safety standard.

## Exploratory human validation

Run `python validate_human.py` to generate CSV tables and 200 dpi figures in
`figures/stage1_human_validation/`. The command refuses to overwrite an existing
output directory; use `--output` to choose another. The default experiment uses
five seeds and ten simulated minutes for each requested hour, and compares
fixed-speed versus adaptive entry and 0.2 s versus 0.1 s time steps at 08:00.
These are exploratory empty-start runs, not steady-state estimates. The
reported t intervals and paired tests assume independent replications and are
particularly uncertain with only five. Paired runs verify identical generated
arrivals, but the simulator does not yet use separate named streams internally.

The detector combines model lanes, while the assumed mainline workbook
detector has no verified location in the simulated road. Ramp observations
are reported separately; there is no verified matching simulated ramp
detector. Moreover, observed flows are also used as demand inputs. Consequently
the comparison is diagnostic, not independent validation or calibration.
The cumulative queue figure is a warm-up diagnostic, not proof of stationarity.
No candidate entry rule or time step is made the default.

Run `python diagnose_human.py` for additional 08:00 boundary diagnostics.
It compares the existing baseline with fixed-speed entry, no ramp arrivals,
and no exiting traffic, using the same seeds and verified mainline arrival
times. Removing ramp arrivals changes subsequent random draws, so other
vehicle attributes are not necessarily paired in that comparison. These
counterfactuals are diagnostic only, not validated changes. The script writes
to a new directory and will not overwrite an existing one.

### Stage 1 checks (no traffic-model change)

- `python stage1_checks.py` writes workbook detector identity (coordinates and
  distances), hourly demand versus IDM equilibrium capacity, and a runtime
  profile to `figures/stage1_checks/`. The IDM lane capacity is derived in
  `capacity.py` and equals about 2,137 veh/h at about 59 km/h for the default
  human parameters.
- `python warmup_study.py` runs five one-hour, 08:00 seeds and writes cumulative
  means, MSER truncation points, slope tests and per-route accounting to
  `figures/stage1_warmup/`.
- `python entry_diagnostic.py` records admission speeds of mainline vehicles
  and writes the per-lane admission rate to `figures/stage1_entry/`.

Findings are exploratory: the model's road state (detector flow, speed and
vehicles on the road) is stationary after a few minutes, but the boundary queue
grows linearly. Under the default adaptive entry rule every admitted mainline
vehicle enters at under half its nominal speed (median about 3 km/h), so each
lane admits about 1,280 veh/h, roughly 60% of its IDM capacity and of its
workbook-derived demand. Separately, through demand after the exit is 1.3 to
1.4 times the capacity of the two continuing lanes in the studied hours, so
removing the entry limit would expose a weaving bottleneck. The workbook shows
that `0101hrr0197ra` shares coordinates with three MONICA lane detectors
(consistent with three mainline lanes), while `0100vwb0199ra` is a separate
point about 120 m away; the workbook does not label it as a ramp. Entry and
detector mappings remain assumptions pending your decision.

## Stage 3: SDEs, Cox demand, Levy jumps and incidents

Run `python run_stage3.py` to regenerate every Stage 3 figure and table in
`figures/stage3/` (new directory required; existing ones are never overwritten).
Equations are in the docstrings of `sde.py`, `demand_sde.py` and `levy.py`.

- **Human velocity noise** is the SDE $dv=a_{IDM}dt+\sigma dW$ solved by
  Euler-Maruyama (the default, `DrivingParameters.noise_model="white"`, unchanged).
  `noise_model="ou"` gives coloured noise $dv=(a+\xi)dt$,
  $d\xi=-\xi/\tau\,dt+\sqrt{2/\tau}\,\sigma dW$ with exact transitions, where $\sigma$ is
  the stationary standard deviation of $\xi$ and one child stream per vehicle keeps
  common random numbers paired. Convergence against the exact OU solution gives
  fitted orders 1.02 (strong) and 1.03 (weak, variance); see `em_convergence.png`.
- **Demand**: `demand_sde.cox_rate` builds a Cox intensity $m(t)(1+X_t)$ with $X$ an
  OU process (assumed 5-minute correlation time and 15% stationary relative std) as a
  `PiecewiseConstantRate`, so it plugs into `simulate(highway_rate=..., ramp_rate=...)`.
  The simulated count variance matches $E[\Lambda]+\mathrm{Var}[\Lambda]$.
- **AV phantom braking**: a compound-Poisson process per AV in on-road time (rate,
  uniform brake depth and duration, all assumed with `SOURCE: TODO`), passed through
  `simulate(phantom_config=PhantomBrakingConfig(rate_per_av_hour=...))`. Schedules are
  drawn per vehicle id, so they are paired across AV shares.
- **Incidents**: an independent Poisson stream of lane blockers
  (`simulate(incident_config=IncidentConfig(rate_per_hour=...))`); a blocker is a
  stationary vehicle that is not part of `result["vehicles"]`. Vehicles cannot bypass
  it unless discretionary lane changes are on, and conflicts with blockers are excluded
  from the TTC episode counts (they are not car-following conflicts). Both processes
  are disabled by default, and the all-human baseline output was verified unchanged.

The shockwave experiment (`shockwave.py`) uses a single-lane platoon of 80 vehicles whose
leader brakes with a forced pulse (4 m/s^2 for 2 s, assumed); the same perturbation is
applied at every AV share. With the assumed AV parameters (0.9 s headway, 1.0 m/s^2
maximum acceleration, 1.5 m/s^2 comfortable deceleration, none calibrated) the speed
dip decays along the platoon at every share, but more slowly as the AV share rises, so
the perturbation reaches more followers (about 18 of 79 at 0% AV and 48 at 100% AV),
and bumper gaps shrink. `av_parameter_attribution.csv` shows that, in this setup, the
assumed AV maximum acceleration and headway drive the longer reach. No TTC episode at or
below 1.5 s occurred in these runs. This is a statement about assumed parameters and one
perturbation, not about real AVs, and not a safety claim.

## Stages 4-6 and the final pipeline

`python run_final.py --budget quick|full` regenerates Stages 3-6 into `figures/final_<budget>/`
and writes `FINAL_REPORT.md` (computed from the outputs; includes the assumed-parameter table
with justification placeholders). Runtime on 10 cores: quick about 20 min, full roughly 30 min or more.
Each stage also runs alone: `calibrate.py` (Stage 4), `optimize.py` (Stage 5), `sensitivity.py` (Stage 6).

- **Stage 4**: Metropolis-Hastings on a Gaussian-process emulator of the simulator (the likelihood is
  intractable and a run costs seconds). Recovery is tested on synthetic data; the workbook's 17:00 hour
  is held out. Only the time headway is clearly constrained; AV parameters are not calibrated.
- **Stage 5**: simulated annealing (geometric and linear cooling) over AV share, speed cap and ramp
  metering, with common random numbers, a 1-D sweep, a coarse grid, an exhaustive reference lattice
  and fresh-seed validation. The working near-miss criterion (0.5 critical episodes per 1,000 admitted)
  is applied with an exact one-sided Poisson upper bound; a share is "supported" only if the bound
  is within the limit, which needs enough exposure even with zero events.
- **Stage 6**: one-at-a-time tornado, Morris and Sobol (SALib, bootstrap intervals, convergence check)
  on a GP emulator, the AV-share x phantom-braking phase diagram, and SA-optimal policies under the
  leading assumptions. Interpret emulator-based indices with the reported leave-one-out R^2.

## Simulation GIFs

Run `python render_simulation_gifs.py --hours 8 17 --output figures/new_gifs`
to create two human-only baseline GIFs. Use `--output` to select a new output
directory; existing directories are never overwritten. Use `--hours` to select
baseline periods and `--duration` and `--clip-start` (seconds) to change the
excerpt. Previously generated comparisons remain in
`figures/simulation_comparisons/`.

By default, each animation shows seconds 540–600 of a ten-minute, empty-start
simulation using the first validation seed. These are the same settings and
horizon as the ten-minute validation runs; they are not excerpts from the
full-hour runs. Playback is accelerated with the same simulated-time spacing
across settings. Blue vehicles continue, green vehicles enter, and orange
vehicles exit; the title reports the total boundary waiting queue. These are
human-only examples, not steady-state or AV results.

Previously generated illustrative AV scenarios are grouped by assumed AV
share and setting in `figures/robotaxi_gifs/`. Purple vehicles are AVs on any
route; human vehicle colors continue to show routes. The current GIF command
renders human-only scenarios. The share is a probability per generated vehicle,
so the realized share varies. An integer seed is required for AV scenarios.

## Autonomous vehicle assumptions

The optional `--av-share` flag also works with `run_all.py` and
`run_monte_carlo.py`. Zero remains the default and preserves the existing
human-only dynamics. AV scenarios are illustrative and **not calibrated**:
the workbook contains no AV observations. Default AV assumptions in
`config.py` are a 0.9 s time headway with uniform ±0.1 s variation, maximum
acceleration 1.0 m/s², comfortable deceleration 1.5 m/s², and velocity-noise
coefficient zero. Each parameter has a `SOURCE: TODO` placeholder. The
default human noise is also zero; no comparison of noise reduction is implied.
AV-specific cooperation has not been implemented; phantom braking is available (see Stage 3).

AV type marks and headway draws use separate named streams and are paired
across shares for identical generated arrivals. Other simulator randomness is
still shared, so full common-random-number alignment is not guaranteed after
traffic trajectories diverge. When measurements are enabled, TTC episodes are
also grouped by follower and leader type; the Monte Carlo CSV currently reports
aggregate metrics only. These proxies do not establish real-world safety, and
the user-selected rate limit is not a validated real-world safety standard.

After generating `monte_carlo_results.csv`, open `experiment_pipeline.ipynb` for hypothesis tests, result visualizations and an opt-in sensitivity experiment.

## Monte Carlo replications

Run independent simulations without recording animation frames and save one summary row per seed. The terminal displays an overall progress bar with an ETA and a separate progress bar for each currently running replication:

`python run_monte_carlo.py --runs 1000`

The default weekday arrival rates use the workbook's 08:00-08:59 intensities: 6,363.1 vehicles/hour for mainline detector `0101hrr0197ra` and 1,043.9 vehicles/hour for on-ramp detector `0100vwb0199ra`. Each CSV row includes throughput in vehicles/hour (completed vehicles divided by simulated duration) and speed in km/h (time-weighted average across active vehicles; blank if no vehicle-time was observed). The script writes results to `monte_carlo_results.csv`. Use `--workers` to cap the number of worker processes, or `--duration`, `--dt`, and `--seed` to change the run configuration.
