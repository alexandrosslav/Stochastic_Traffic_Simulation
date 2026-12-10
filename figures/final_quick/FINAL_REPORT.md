# Final report (exploratory; assumed AV parameters)

## Scope and recommendation
The model is a microscopic A10 weaving-section simulator with assumed, uncalibrated AV behaviour.
TTC and hard-braking counts are simulation proxies, not crashes or evidence of real-world safety.
No AV share is supported as meeting the working criterion: the exact-Poisson upper bound exceeds 0.5 per 1,000 admitted vehicles for every share (insufficient exposure and/or observed episodes). **No safe share is claimed.**

Optimisation (fresh-seed validation, objective in seconds; weights are assumptions):
| candidate | policy | paired_diff_vs_baseline | ci_lower | ci_upper |
|---|---|---|---|---|
| all-human baseline | share 0%, cap 130 km/h, meter off | 0.0 | 0.0 | 0.0 |
| 1-D sweep optimum | share 40%, cap 130 km/h, meter off | -4.26 | -21.36 | 12.83 |
| coarse-grid optimum | share 0%, cap 130 km/h, meter 600 | -10.76 | -22.69 | 1.18 |
| SA best | share 0%, cap 130 km/h, meter 600 | -10.76 | -22.69 | 1.18 |
| exhaustive optimum | share 0%, cap 130 km/h, meter 600 | -10.76 | -22.69 | 1.18 |

Exhaustive optimum on the common-random-number lattice: **share 0%, cap 130 km/h, meter 600**; SA success rate
56% (1-D recovery of the sweep optimum 100%).
A candidate is an improvement only if its paired interval excludes 0.

## What decides the verdict (Sobol total indices of net benefit)
| factor | S1 | ST | ST_conf |
|---|---|---|---|
| av_share | 0.226 | 0.573 | 0.212 |
| av_time_headway_s | 0.17 | 0.351 | 0.113 |
| phantom_rate | 0.085 | 0.281 | 0.11 |
| human_time_headway_s | 0.024 | 0.26 | 0.105 |
| phantom_depth | 0.094 | 0.126 | 0.039 |
| incident_rate | 0.019 | 0.087 | 0.036 |
Emulator leave-one-out R^2 (net benefit): 0.70.
Phase diagram verdict counts (AV share x phantom-braking rate): {'inconclusive': 31, 'AVs hurt': 4, 'AVs help': 1}.
SA-optimal policy under the leading assumptions:
| factor | level | value | sa_best_share | sa_best_meter |
|---|---|---|---|---|
| base | nan | nan | 0.0 | 900.0 |
| av_time_headway_s | low | 0.6 | 1.0 | off |
| av_time_headway_s | high | 1.2 | 0.0 | 900.0 |
| phantom_rate | low | 0.0 | 0.0 | 900.0 |
| phantom_rate | high | 40.0 | 0.0 | 900.0 |

## Calibration (human parameters, workbook means only)
| parameter | q05 | q50 | q95 | constrained | rhat |
|---|---|---|---|---|---|
| human_v0_kmh | 92.63 | 107.3 | 124.52 | False | 1.02 |
| human_time_headway_s | 0.82 | 0.98 | 1.31 | True | 1.02 |
| human_max_acceleration | 1.22 | 1.92 | 2.46 | False | 1.0 |
| human_comfortable_deceleration | 1.03 | 1.59 | 2.99 | False | 1.02 |
| human_sigma | 0.01 | 0.14 | 0.28 | False | 1.02 |
Synthetic-recovery coverage at 90%: 5/5. The 17:00 hour is held out because its
speed is below anything the simulator produces. AV parameters and phantom braking are NOT calibrated.

## Limitations
- Finite-horizon runs from an empty road; the default adaptive entry rule limits inflow (Stage 1) and is unchanged pending your decision.
- The detector mapping is an assumption and observed flows also set the simulated demand (no independent validation).
- Breakdown (speed < 50 km/h for 300 s) never occurs in these runs, so its penalty is inactive.
- Sobol indices describe an emulator of noisy paired runs; check the R^2 above.

## Assumed parameters (value and justification placeholders)
| Parameter | Value | Note | Justification |
|---|---|---|---|
| `start_hour` | 7 | ASSUMPTION: morning peak window | TODO: justification |
| `n_hours` | 1 | ASSUMPTION | TODO: justification |
| `detector_x_m` | 450.0 | ASSUMPTION: within the weaving section | TODO: justification |
| `interval_s` | 60.0 | ASSUMPTION: one-minute aggregation | TODO: justification |
| `breakdown_speed_kmh` | 50.0 | ASSUMPTION: illustrative congestion threshold | TODO: justification |
| `breakdown_duration_s` | 300.0 | ASSUMPTION: five consecutive minutes | TODO: justification |
| `hard_braking_mps2` | 4.0 | ASSUMPTION: illustrative braking threshold | TODO: justification |
| `hours` | (7, 8, 12, 17) | ASSUMPTION: requested comparison periods | TODO: justification |
| `duration_s` | 600.0 | ASSUMPTION: ten-minute preliminary runs | TODO: justification |
| `dt_s` | 0.1 | ASSUMPTION: existing time step | TODO: justification |
| `candidate_dt_s` | 0.2 | ASSUMPTION: performance experiment only | TODO: justification |
| `replications` | 5 | ASSUMPTION: exploratory sample size | TODO: justification |
| `confidence` | 0.95 | ASSUMPTION: conventional confidence level | TODO: justification |
| `duration_s` | 600.0 | ASSUMPTION: match the ten-minute validation runs | TODO: justification |
| `clip_start_s` | 540.0 | ASSUMPTION: show the final simulated minute | TODO: justification |
| `frame_interval_s` | 1.0 | ASSUMPTION: same simulated-time spacing across settings | TODO: justification |
| `fps` | 8 | ASSUMPTION: accelerated playback | TODO: justification |
| `dpi` | 80 | ASSUMPTION: GIF resolution | TODO: justification |
| `share` | 0.0 | ASSUMPTION: human-only default; SOURCE: TODO | TODO: justification |
| `time_headway_s` | 0.9 | ASSUMPTION; SOURCE: TODO | TODO: justification |
| `headway_half_range_s` | 0.1 | ASSUMPTION: uniform variation; SOURCE: TODO | TODO: justification |
| `max_acceleration_mps2` | 1.0 | ASSUMPTION; SOURCE: TODO | TODO: justification |
| `comfortable_deceleration_mps2` | 1.5 | ASSUMPTION; SOURCE: TODO | TODO: justification |
| `noise_sigma` | 0.0 | ASSUMPTION; SOURCE: TODO | TODO: justification |
| `hour` | 8 | ASSUMPTION: morning-peak hour used for the warm-up study | TODO: justification |
| `replications` | 5 | ASSUMPTION: exploratory sample size | TODO: justification |
| `full_duration_s` | 3600.0 | ASSUMPTION: one profile hour | TODO: justification |
| `profile_duration_s` | 600.0 | ASSUMPTION: ten-minute profiling run | TODO: justification |
| `mser_max_fraction` | 0.5 | ASSUMPTION: never truncate more than half | TODO: justification |
| `entry_discard_s` | 120.0 | ASSUMPTION: skip the empty-road start-up when measuring entries | TODO: justification |
| `profile_top_functions` | 12 | ASSUMPTION: rows kept in the profile table | TODO: justification |
| `mean_reversion_per_s` | 1 / 300 | ASSUMPTION: five-minute correlation time | TODO: justification |
| `relative_std` | 0.15 | ASSUMPTION: stationary std of the relative deviation X | TODO: justification |
| `cell_s` | 10.0 | ASSUMPTION: intensity held constant on 10 s cells | TODO: justification |
| `max_relative_deviation` | 1.0 | ASSUMPTION: X is clipped to [-1, 1] (intensity >= 0) | TODO: justification |
| `rate_per_av_hour` | 0.0 | ASSUMPTION: disabled by default; SOURCE: TODO | TODO: justification |
| `max_on_road_s` | 300.0 | ASSUMPTION: horizon over which events are pre-sampled | TODO: justification |
| `depth_min_mps2` | 2.0 | ASSUMPTION: jump size (deceleration); SOURCE: TODO | TODO: justification |
| `depth_max_mps2` | 6.0 | ASSUMPTION: uniform depth law; SOURCE: TODO | TODO: justification |
| `duration_min_s` | 1.0 | ASSUMPTION: jump duration; SOURCE: TODO | TODO: justification |
| `duration_max_s` | 3.0 | ASSUMPTION: uniform duration law; SOURCE: TODO | TODO: justification |
| `rate_per_hour` | 0.0 | ASSUMPTION: disabled by default; SOURCE: TODO | TODO: justification |
| `mean_duration_s` | 120.0 | ASSUMPTION: exponential duration, clipped below | TODO: justification |
| `max_duration_s` | 600.0 | ASSUMPTION | TODO: justification |
| `margin_m` | 100.0 | ASSUMPTION: keep incidents away from the weave boundaries | TODO: justification |
| `em_theta_per_s` | 1.0 | ASSUMPTION: test OU parameters | TODO: justification |
| `em_sigma` | 1.0 | ASSUMPTION | TODO: justification |
| `em_x0` | 1.0 | ASSUMPTION | TODO: justification |
| `em_horizon_s` | 1.0 | ASSUMPTION | TODO: justification |
| `em_paths` | 20000 | ASSUMPTION: Monte Carlo paths | TODO: justification |
| `em_fine_log2` | 12 | ASSUMPTION: reference grid has 2^12 steps | TODO: justification |
| `em_levels` | (2, 3, 4, 5, 6, 7, 8) | ASSUMPTION: step counts 2^k | TODO: justification |
| `demand_hour` | 8 | ASSUMPTION | TODO: justification |
| `demand_paths_shown` | 3 | ASSUMPTION | TODO: justification |
| `platoon_size` | 80 | ASSUMPTION | TODO: justification |
| `platoon_speed_mps` | 22.0 | ASSUMPTION: initial equilibrium speed | TODO: justification |
| `perturbation_depth_mps2` | 4.0 | ASSUMPTION: forced leader brake depth | TODO: justification |
| `perturbation_duration_s` | 2.0 | ASSUMPTION | TODO: justification |
| `perturbation_start_s` | 20.0 | ASSUMPTION | TODO: justification |
| `platoon_duration_s` | 250.0 | ASSUMPTION | TODO: justification |
| `platoon_shares` | (0.0, 0.25, 0.5, 0.75, 1.0) | ASSUMPTION | TODO: justification |
| `platoon_replications` | 15 | ASSUMPTION | TODO: justification |
| `dip_threshold_mps` | 1.0 | ASSUMPTION: speed drop that counts as "affected" | TODO: justification |
| `sample_path_vehicles` | 3 | ASSUMPTION: AV phantom-braking paths shown | TODO: justification |
| `sample_path_rate_per_hour` | 120.0 | ASSUMPTION: illustrative rate for the figure only | TODO: justification |
| `hour` | 8 | ASSUMPTION: morning-peak demand profile | TODO: justification |
| `duration_s` | 420.0 | ASSUMPTION: finite-horizon runs, not steady state | TODO: justification |
| `discard_s` | 120.0 | ASSUMPTION: skip the empty-road start-up in window metrics | TODO: justification |
| `phantom_rate_per_av_hour` | 2.0 | ASSUMPTION: central scenario; SOURCE: TODO | TODO: justification |
| `phantom_depth_mean_mps2` | 4.0 | ASSUMPTION: depth range is mean +/- 1; SOURCE: TODO | TODO: justification |
| `ucb_confidence` | 0.95 | ASSUMPTION: one-sided exact Poisson bound | TODO: justification |
| `speed_cap_levels_kmh` | (80.0, 100.0, 130.0) | ASSUMPTION; 130 is non-binding | TODO: justification |
| `meter_levels_veh_per_h` | (None, 900.0, 600.0, 400.0) | ASSUMPTION | TODO: justification |
| `hours` | (7, 8, 12) | ASSUMPTION: calibration hours the model can represent | TODO: justification |
| `design_n` | 96 | ASSUMPTION: Sobol design of simulator runs per hour | TODO: justification |
| `discrepancy_rel` | 0.10 | ASSUMPTION: relative model+data error (workbook has no variances) | TODO: justification |
| `constrained_ratio` | 0.7 | ASSUMPTION: posterior/prior std below this = "constrained" | TODO: justification |
| `propagation_share` | 0.5 | ASSUMPTION | TODO: justification |
| `iterations` | 40 | ASSUMPTION | TODO: justification |
| `restarts` | 8 | ASSUMPTION | TODO: justification |
| `t0_fraction` | 0.03 | ASSUMPTION: start temperature as a fraction of the baseline cost | TODO: justification |
| `t_end_fraction` | 0.001 | ASSUMPTION | TODO: justification |
| `coarse_share_levels` | (0.0, 0.5, 1.0) | ASSUMPTION: coarse grid | TODO: justification |
| `design_n` | 256 | ASSUMPTION: Sobol design of paired simulator runs | TODO: justification |
| `phase_rates_per_hour` | (0.0, 2.0, 5.0, 10.0, 20.0, 40.0) | ASSUMPTION | TODO: justification |
| `factor_ranges` | field(default_factory=lambda: { | ASSUMPTION; SOURCE: TODO for AV factors | TODO: justification |
| `root_seed` | 20261210 | ASSUMPTION: arbitrary fixed root entropy | TODO: justification |
