import unittest
from dataclasses import replace

import numpy as np

from config import (
    AVConfig, DemandSDEConfig, IncidentConfig, PhantomBrakingConfig, ScenarioConfig, SeedTree,
)
from demand import PiecewiseConstantRate
from demand_sde import cox_rate, integrated_intensity_variance, ou_path
from levy import (
    make_blocker, phantom_deceleration, sample_incidents, sample_phantom_events,
)
from models import DrivingParameters, Highway, TrafficParameters, Vehicle
from sde import em_ou_moments, em_vs_exact, fitted_order, ou_exact_moments, ou_exact_update
from shockwave import build_platoon, platoon_metrics, run_platoon
from simulation import move_vehicles, simulate
from traffic import assign_av_types, assign_phantom_events


class EulerMaruyamaTests(unittest.TestCase):
    def test_orders_against_exact_ou(self):
        table = em_vs_exact(1.0, 1.0, 1.0, 1.0, 4000, 10, (2, 3, 4, 5, 6), np.random.default_rng(3))
        self.assertAlmostEqual(fitted_order(table.dt, table.strong_rms_error), 1.0, delta=0.15)
        self.assertAlmostEqual(fitted_order(table.dt, table.weak_variance_error), 1.0, delta=0.1)
        row = table.iloc[2]
        self.assertAlmostEqual(row.sample_variance / row.em_variance_closed_form, 1.0, delta=0.08)

    def test_closed_form_moments_converge_to_exact(self):
        exact = ou_exact_moments(2.0, 1.5, 0.7, 1.0)
        fine = em_ou_moments(2.0, 1.5, 0.7, 1.0, 100000)
        self.assertAlmostEqual(fine[0], exact[0], places=4)
        self.assertAlmostEqual(fine[1], exact[1], places=4)

    def test_exact_update_has_exact_moments(self):
        z = np.random.default_rng(4).normal(size=200000)
        x = ou_exact_update(np.full(z.size, 5.0), 0.8, 1 / 3.0, 2.0, z)
        mean, var = ou_exact_moments(1 / 3.0, 2.0 * np.sqrt(2 / 3.0), 5.0, 0.8)
        self.assertAlmostEqual(x.mean(), mean, delta=0.02)
        self.assertAlmostEqual(x.var(), var, delta=0.03 * var)


class CoxDemandTests(unittest.TestCase):
    def test_ou_path_matches_explicit_recursion(self):
        cfg = DemandSDEConfig(max_relative_deviation=50.0)
        path = ou_path(cfg, 50, np.random.default_rng(5))
        z = np.random.default_rng(5).normal(size=50)
        rho = np.exp(-cfg.mean_reversion_per_s * cfg.cell_s)
        x = [cfg.relative_std * z[0]]
        for k in range(1, 50):
            x.append(ou_exact_update(x[-1], cfg.cell_s, cfg.mean_reversion_per_s,
                                     cfg.relative_std, z[k]))
        np.testing.assert_allclose(path, np.clip(x, -1, 50), rtol=1e-9)
        self.assertTrue(0 < rho < 1)

    def test_cox_counts_are_overdispersed_with_theoretical_variance(self):
        cfg = DemandSDEConfig()
        base = PiecewiseConstantRate([6363.1])
        rng = np.random.default_rng(6)
        replications = 2000
        lam = np.array([cox_rate(base, cfg, rng).integral(0, 3600) for _ in range(replications)])
        counts = rng.poisson(lam)
        expected_mean = base.integral(0, 3600)
        expected_var = expected_mean + integrated_intensity_variance(cfg, base.rates[0], 3600)
        self.assertLess(abs(counts.mean() - expected_mean), 4 * np.sqrt(expected_var / replications))
        self.assertAlmostEqual(counts.var(ddof=1) / expected_var, 1.0, delta=0.15)
        self.assertGreater(counts.var(ddof=1) / counts.mean(), 5.0)

    def test_intensity_nonnegative_and_invalid_inputs(self):
        rate = cox_rate(PiecewiseConstantRate([1000.0]), DemandSDEConfig(relative_std=2.0),
                        np.random.default_rng(1))
        self.assertTrue(np.all(rate.rates >= 0))
        with self.assertRaises(ValueError):
            cox_rate(PiecewiseConstantRate([1000.0]), DemandSDEConfig(cell_s=7.0),
                     np.random.default_rng(1))


class PhantomBrakingTests(unittest.TestCase):
    def test_compound_poisson_moments(self):
        cfg = PhantomBrakingConfig(rate_per_av_hour=36.0)
        rng = np.random.default_rng(7)
        counts, losses = [], []
        for _ in range(20000):
            events = sample_phantom_events(rng, cfg)
            counts.append(len(events))
            losses.append(sum(depth * (end - start) for start, end, depth in events))
        lam_t = cfg.rate_per_av_hour * cfg.max_on_road_s / 3600
        e_d, e_tau = 4.0, 2.0
        e_d2, e_tau2 = 16 / 12 + 16, 4 / 12 + 4
        counts, losses = np.array(counts), np.array(losses)
        self.assertAlmostEqual(counts.mean(), lam_t, delta=4 * np.sqrt(lam_t / 20000))
        self.assertAlmostEqual(counts.var(), lam_t, delta=0.1 * lam_t)
        self.assertAlmostEqual(losses.mean(), lam_t * e_d * e_tau, delta=0.05 * lam_t * e_d * e_tau)
        self.assertAlmostEqual(losses.var(), lam_t * e_d2 * e_tau2, delta=0.1 * lam_t * e_d2 * e_tau2)

    def test_deceleration_lookup(self):
        events = ((1.0, 3.0, 2.0), (2.0, 4.0, 5.0))
        values = [phantom_deceleration(events, a) for a in (0.5, 1.5, 2.5, 3.5, 4.0)]
        self.assertEqual(values, [0.0, 2.0, 5.0, 5.0, 0.0])

    def test_pulse_changes_speed_by_exactly_depth_times_dt(self):
        vehicle = Vehicle(0, 0.0, 20.0, 2, "through", 0.0, phantom_events=((0.0, 1.0, 5.0),))
        move_vehicles([vehicle], 0.1, Highway(), DrivingParameters())
        self.assertAlmostEqual(vehicle.v, 20.0 - 0.5, places=9)
        self.assertAlmostEqual(vehicle.on_road_time, 0.1)

    def test_schedules_are_paired_across_av_shares(self):
        phantom = PhantomBrakingConfig(rate_per_av_hour=3600.0)
        schedules = {}
        for share in (0.5, 1.0):
            vehicles = [Vehicle(i, 0.0, 20.0, 2, "through", 0.0) for i in range(60)]
            assign_av_types(vehicles, AVConfig(share=share), 99)
            assign_phantom_events(vehicles, phantom, 99)
            schedules[share] = {v.id: v.phantom_events for v in vehicles if v.vehicle_type == "av"}
        half, full = schedules[0.5], schedules[1.0]
        self.assertTrue(set(half) < set(full))
        self.assertTrue(all(half[i] == full[i] for i in half))
        self.assertTrue(any(half.values()))

    def test_humans_get_no_phantom_events(self):
        vehicles = [Vehicle(i, 0.0, 20.0, 2, "through", 0.0) for i in range(20)]
        assign_phantom_events(vehicles, PhantomBrakingConfig(rate_per_av_hour=3600.0), 5)
        self.assertTrue(all(v.phantom_events == () for v in vehicles))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            assign_phantom_events([], PhantomBrakingConfig(depth_min_mps2=7.0), 1)


class OUNoiseTests(unittest.TestCase):
    def make_vehicles(self, n):
        return [Vehicle(i, -3.0e6 + 1000.0 * i, 20.0, 2, "through", 0.0) for i in range(n)]

    def test_stationary_std_and_autocorrelation(self):
        n, dt, tau, sigma = 3000, 0.5, 5.0, 0.4
        params = DrivingParameters(sigma=sigma, noise_model="ou", ou_time_scale_s=tau)
        vehicles = self.make_vehicles(n)
        highway = Highway(upstream_length=4.0e6)
        rng = np.random.default_rng(8)
        states = []
        for _ in range(12):
            move_vehicles(vehicles, dt, highway, params, rng)
            states.append([v.noise_state for v in vehicles])
        states = np.array(states)
        self.assertAlmostEqual(states[1:].std(), sigma, delta=0.04 * sigma)
        lag1 = np.corrcoef(states[5], states[6])[0, 1]
        self.assertAlmostEqual(lag1, np.exp(-dt / tau), delta=0.05)

    def test_child_streams_make_noise_independent_of_order(self):
        params = DrivingParameters(sigma=0.4, noise_model="ou")
        highway = Highway(upstream_length=4.0e6)
        runs = []
        for order in (1, -1):
            vehicles = self.make_vehicles(5)
            move_vehicles(vehicles[::order], 0.1, highway, params, None, SeedTree(3))
            runs.append({v.id: v.noise_state for v in vehicles})
        self.assertEqual(runs[0], runs[1])

    def test_white_noise_remains_default(self):
        self.assertEqual(DrivingParameters().noise_model, "white")
        with self.assertRaises(ValueError):
            simulate(Highway(), TrafficParameters(), duration=1, p=DrivingParameters(noise_model="x"))


class IncidentTests(unittest.TestCase):
    def test_follower_stops_behind_blocker_and_resumes(self):
        highway = Highway()
        blocker = make_blocker(replace_incident(300.0, 2), 0)
        follower = Vehicle(0, 0.0, 20.0, 2, "through", 0.0)
        params = DrivingParameters()
        vehicles = [blocker, follower]
        for _ in range(900):
            move_vehicles(vehicles, 0.1, highway, params)
            self.assertLessEqual(follower.x, blocker.x - blocker.length + 1e-9)
        self.assertEqual(blocker.x, 300.0)
        self.assertLess(follower.v, 0.1)
        vehicles.remove(blocker)
        for _ in range(100):
            move_vehicles(vehicles, 0.1, highway, params)
        self.assertGreater(follower.v, 5.0)

    def test_incident_sampling_and_simulation(self):
        cfg = IncidentConfig(rate_per_hour=7200.0, mean_duration_s=10.0, max_duration_s=20.0)
        events = sample_incidents(np.random.default_rng(2), cfg, Highway(), 600.0)
        self.assertTrue(all(e.end_s - e.start_s <= 20.0 + 1e-9 for e in events))
        self.assertTrue(all(100.0 <= e.x <= 800.0 for e in events))
        self.assertAlmostEqual(len(events), 1200, delta=4 * np.sqrt(1200))
        result = simulate(
            Highway(), TrafficParameters(), duration=60, seed=11, record_frames=False,
            incident_config=replace(cfg, rate_per_hour=600.0),
        )
        self.assertTrue(result["incidents"])
        self.assertTrue(all(v.id >= 0 for v in result["vehicles"]))
        self.assertTrue(all(i["placed_at_s"] is None or i["placed_at_s"] >= i["start_s"]
                            for i in result["incidents"]))

    def test_disabled_features_leave_simulation_unchanged(self):
        kwargs = dict(duration=30, seed=13, record_frames=False)
        plain = simulate(Highway(), TrafficParameters(), **kwargs)
        quiet = simulate(Highway(), TrafficParameters(), phantom_config=PhantomBrakingConfig(),
                         incident_config=IncidentConfig(), **kwargs)
        self.assertEqual(plain["vehicles"], quiet["vehicles"])
        self.assertEqual(plain["queue_lengths"], quiet["queue_lengths"])

    def test_phantom_braking_reaches_simulation(self):
        phantom = PhantomBrakingConfig(rate_per_av_hour=7200.0)
        result = simulate(
            Highway(), TrafficParameters(), duration=60, seed=11, record_frames=False,
            av_config=AVConfig(share=1.0), phantom_config=phantom,
        )
        self.assertTrue(any(v.phantom_events for v in result["vehicles"]))
        self.assertTrue(any(v.on_road_time > 0 for v in result["vehicles"]))


def replace_incident(x, lane):
    from levy import Incident
    return Incident(0.0, 1.0e6, lane, x)


class PlatoonTests(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(ScenarioConfig().stage3, platoon_size=12, platoon_duration_s=60.0)
        self.av = AVConfig()

    def test_leader_dip_equals_depth_times_duration(self):
        times, x, v, types, vehicles = run_platoon(self.cfg, self.av, 0.0, 5, 0.1)
        metrics, _ = platoon_metrics(self.cfg, times, x, v, vehicles, 1.5)
        self.assertAlmostEqual(
            metrics["leader_dip_mps"],
            self.cfg.perturbation_depth_mps2 * self.cfg.perturbation_duration_s, delta=0.05)

    def test_equilibrium_platoon_is_stationary_without_perturbation(self):
        quiet = replace(self.cfg, perturbation_depth_mps2=1e-9)
        for share in (0.0, 1.0):
            times, x, v, types, vehicles = run_platoon(quiet, self.av, share, 5, 0.1)
            self.assertLess(np.abs(v - quiet.platoon_speed_mps).max(), 1e-6)

    def test_marks_are_nested_across_shares(self):
        low = {v.id for v in build_platoon(self.cfg, self.av, 0.25, 8) if v.vehicle_type == "av"}
        high = {v.id for v in build_platoon(self.cfg, self.av, 0.75, 8) if v.vehicle_type == "av"}
        self.assertTrue(low <= high)


if __name__ == "__main__":
    unittest.main()
