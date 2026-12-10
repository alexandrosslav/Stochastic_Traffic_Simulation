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
- `experiment.ipynb`: Experiment configurations, simulation runs and animation.
- `experiment_pipeline.ipynb`: Replication-level statistical analysis, scenario tests and Morris sensitivity screening.

## Setup

Install the dependencies:

`pip install -r requirements.txt`

Run `python run_all.py` to inspect the workbook, run the current tests and run
one 10-minute constant-demand baseline simulation. This is not yet the full
calibrated pipeline; the workbook demand loader is still to be implemented.

After generating `monte_carlo_results.csv`, open `experiment_pipeline.ipynb` for hypothesis tests, result visualizations and an opt-in sensitivity experiment.

## Monte Carlo replications

Run independent simulations without recording animation frames and save one summary row per seed. The terminal displays an overall progress bar with an ETA and a separate progress bar for each currently running replication:

`python run_monte_carlo.py --runs 1000`

The default weekday arrival rates use the workbook's 08:00-08:59 intensities: 6,363.1 vehicles/hour for mainline detector `0101hrr0197ra` and 1,043.9 vehicles/hour for on-ramp detector `0100vwb0199ra`. Each CSV row includes throughput in vehicles/hour (completed vehicles divided by simulated duration) and speed in km/h (time-weighted average across active vehicles; blank if no vehicle-time was observed). The script writes results to `monte_carlo_results.csv`. Use `--workers` to cap the number of worker processes, or `--duration`, `--dt`, and `--seed` to change the run configuration.
