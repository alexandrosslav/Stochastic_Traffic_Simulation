import unittest

import numpy as np

from capacity import implied_time_headway, lane_capacity, lane_flow
from idm import idm_acceleration
from models import Vehicle
from stage1_checks import haversine_m
from warmup_study import cumulative_mean, mser_truncation


class IDMCapacityTests(unittest.TestCase):
    def test_equilibrium_gap_gives_zero_acceleration(self):
        template = Vehicle(0, 0.0, 0.0, 1, "through", 0.0)
        for speed in (10.0, 20.0, 25.0):
            gap = (template.min_gap + speed * template.time_headway) / np.sqrt(
                1 - (speed / template.desired_speed) ** 4
            )
            follower = Vehicle(0, 0.0, speed, 1, "through", 0.0)
            leader = Vehicle(1, gap + template.length, speed, 1, "through", 0.0)
            self.assertAlmostEqual(idm_acceleration(follower, leader), 0.0, places=9)

    def test_capacity_tends_to_inverse_headway_for_unbounded_desired_speed(self):
        # With v0 -> infinity, q(v) = v / (L + s0 + vT) rises towards 1/T.
        template = Vehicle(0, 0.0, 0.0, 1, "through", 0.0, desired_speed=1.0e4)
        capacity, _ = lane_capacity(template)
        self.assertAlmostEqual(capacity / (3600 / template.time_headway), 1.0, delta=0.01)

    def test_implied_headway_inverts_lane_flow(self):
        template = Vehicle(0, 0.0, 0.0, 1, "through", 0.0)
        speed = 20.0
        flow = float(lane_flow(speed, template.desired_speed, template.time_headway,
                               template.min_gap, template.length))
        self.assertAlmostEqual(implied_time_headway(flow, speed, template),
                               template.time_headway, places=9)
        self.assertTrue(np.isnan(implied_time_headway(flow, template.desired_speed, template)))


class WarmupTests(unittest.TestCase):
    def test_mser_finds_known_step_transient(self):
        rng = np.random.default_rng(1)
        series = np.r_[np.full(10, 10.0), np.zeros(50)] + rng.normal(0, 0.01, 60)
        self.assertEqual(mser_truncation(series, 0.5), 10)

    def test_mser_keeps_stationary_series(self):
        series = np.random.default_rng(2).normal(5.0, 1.0, 200)
        self.assertLess(mser_truncation(series, 0.5), 60)

    def test_cumulative_mean_skips_missing_values(self):
        np.testing.assert_allclose(cumulative_mean([np.nan, 2.0, 4.0]), [0.0, 2.0, 3.0])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            mser_truncation([1.0, 2.0], 0.5)


class GeometryTests(unittest.TestCase):
    def test_haversine_one_degree_of_latitude(self):
        self.assertAlmostEqual(haversine_m(0, 0, 1, 0), 111_195, delta=100)
        self.assertEqual(haversine_m(52.3, 4.8, 52.3, 4.8), 0.0)


if __name__ == "__main__":
    unittest.main()
