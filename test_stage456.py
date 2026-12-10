import unittest

import numpy as np

from calibrate import autocorr, ess, split_rhat
from config import ScenarioConfig
from emulator import GP
from models import Highway, TrafficParameters
from optimize import Lattice, anneal
from pipeline import poisson_upper_bound
from simulation import simulate


class StatisticsTests(unittest.TestCase):
    def test_poisson_upper_bound_zero_events(self):
        # Exact: -ln(0.05) = 2.9957 events for zero observed, per unit exposure.
        self.assertAlmostEqual(poisson_upper_bound(0, 1.0, 0.95), -np.log(0.05), places=6)

    def test_rhat_and_ess_for_iid_chains(self):
        x = np.random.default_rng(1).normal(size=(2000, 4))
        self.assertAlmostEqual(split_rhat(x), 1.0, delta=0.02)
        self.assertGreater(ess(x), 0.6 * x.size)
        self.assertAlmostEqual(autocorr(x[:, 0], 5)[0], 1.0)

    def test_gp_recovers_smooth_function(self):
        rng = np.random.default_rng(2)
        X = rng.uniform(0, 1, (80, 2))
        y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
        gp = GP([(0, 1), (0, 1)]).fit(X, y)
        Xt = rng.uniform(0, 1, (50, 2))
        pred, _ = gp.predict(Xt)
        self.assertLess(np.abs(pred - (np.sin(3 * Xt[:, 0]) + Xt[:, 1] ** 2)).max(), 0.1)
        self.assertGreater(gp.loo_r2(), 0.95)


class AnnealingTests(unittest.TestCase):
    class Toy:
        lattice = Lattice(ScenarioConfig().pipeline)

        def cost(self, idx):
            return float((idx[0] - 7) ** 2 + (idx[1] - 1) ** 2 + (idx[2] - 2) ** 2)

    def test_sa_finds_known_minimum_for_both_schedules(self):
        for schedule in ("geometric", "linear"):
            best, cost, distinct, history = anneal(
                self.Toy(), (0, 1, 2), schedule, 150, 2.0, 0.01, np.random.default_rng(3))
            self.assertEqual(best, (7, 1, 2))
            self.assertTrue((history.best.diff().dropna() <= 0).all())
        self.assertAlmostEqual(history.temperature.iloc[0], 2.0)


class ControlTests(unittest.TestCase):
    def test_ramp_metering_limits_ramp_admissions(self):
        rate, duration = 600.0, 120.0
        result = simulate(
            Highway(), TrafficParameters(ramp_meter_veh_per_h=rate, ramp_arrival_rate=0.5),
            duration=duration, seed=4, record_frames=False)
        admitted = [v for v in result["vehicles"] if v.route == "entering"
                    and v not in result["waiting_queues"][0]]
        self.assertLessEqual(len(admitted), rate * duration / 3600 + 1)
        self.assertGreater(len(result["waiting_queues"][0]), 0)

    def test_human_attrs_apply_to_all_vehicles(self):
        result = simulate(Highway(), TrafficParameters(), duration=20, seed=4, record_frames=False,
                          human_attrs={"desired_speed": 20.0, "time_headway": 1.7})
        self.assertTrue(all(v.desired_speed == 20.0 and v.time_headway == 1.7 for v in result["vehicles"]))


if __name__ == "__main__":
    unittest.main()
