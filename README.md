# Stochastic Traffic Simulation

## Modules

- `models.py`: Highway geometry, vehicle characteristics and simulation parameters.
- `traffic.py`: Stochastic arrivals, vehicle generation, waiting queues and departures.
- `idm.py`: Intelligent Driver Model (IDM) for vehicle acceleration and braking.
- `lane_changing.py`: Lane-changing decisions, gap acceptance, active merging and cooperative behaviour.
- `simulation.py`: Vehicle movement, main simulation loop and data collection.
- `visualization.py`: Traffic animations and rolling averages.
- `experiment.ipynb`: Experiment configurations, simulation runs and animation.

## Setup

Install the dependencies:

`pip install -r requirements.txt`

Open `experiment.ipynb` to configure and run the simulation.