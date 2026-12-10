import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from config import SeedTree
from demand import (
    MAINLINE_DETECTOR, RAMP_DETECTOR, PiecewiseConstantRate,
    generate_arrival_times_nhpp, load_workbook_profiles, profile_rates,
)
from models import Highway, TrafficParameters
from simulation import simulate

RATES_PER_HOUR = [1800.0, 5400.0, 3600.0]  # ASSUMPTION: test profile
N_REPS = 400


class NHPPTests(unittest.TestCase):
    def test_integral_exact(self):
        rate = PiecewiseConstantRate(RATES_PER_HOUR)
        self.assertAlmostEqual(rate.integral(0, 3 * 3600), 10800.0)
        self.assertAlmostEqual(rate.integral(1800, 5400), 0.5 * 1800 + 0.5 * 5400)

    def test_counts_match_integral(self):
        """Total count ~ Poisson(Lambda): mean, variance and per-hour means."""
        rate = PiecewiseConstantRate(RATES_PER_HOUR)
        duration = 3 * 3600.0
        tree = SeedTree(1)
        counts = np.zeros((N_REPS, 3))
        for r in range(N_REPS):
            a = np.array(generate_arrival_times_nhpp(
                rate, rate.max_rate, duration, tree.rng(r, "arrivals_highway")))
            counts[r] = np.histogram(a, bins=rate.edges)[0]

        total = counts.sum(axis=1)
        lam = rate.integral(0, duration)
        # z-test on the mean, 4 sigma tolerance
        self.assertLess(abs(total.mean() - lam), 4 * np.sqrt(lam / N_REPS))
        # Poisson dispersion: var/mean ~ 1 (chi-square test on the sample variance)
        stat = (N_REPS - 1) * total.var(ddof=1) / lam
        p = stats.chi2.cdf(stat, N_REPS - 1)
        self.assertTrue(0.001 < p < 0.999)
        for h in range(3):
            lam_h = rate.integral(h * 3600, (h + 1) * 3600)
            self.assertLess(abs(counts[:, h].mean() - lam_h),
                            4 * np.sqrt(lam_h / N_REPS))

    def test_common_random_numbers(self):
        tree = SeedTree(7)
        a = tree.rng(3, "arrivals_ramp").random(5)
        b = tree.rng(3, "arrivals_ramp").random(5)
        c = tree.rng(3, "driver_noise").random(5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_profile_bounds(self):
        rate = PiecewiseConstantRate([100])
        with self.assertRaises(ValueError):
            generate_arrival_times_nhpp(rate, rate.max_rate, 3601, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            rate.integral(0, 3601)
        with self.assertRaises(ValueError):
            rate(-1)
        with self.assertRaises(ValueError):
            PiecewiseConstantRate([float("nan")])


class WorkbookDemandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = load_workbook_profiles(
            Path(__file__).parent / "data" / "intensiteit-snelheid-export.xlsx"
        )

    def test_known_detector_values(self):
        mainline = self.profiles[MAINLINE_DETECTOR]
        ramp = self.profiles[RAMP_DETECTOR]
        self.assertEqual(mainline.intensity_per_hour[8], 6363.1)
        self.assertEqual(ramp.intensity_per_hour[8], 1043.9)
        self.assertEqual(mainline.speed_kmh[8], 71)
        self.assertEqual(ramp.speed_kmh[8], 52)

    def test_profile_window_wraps_midnight(self):
        mainline, ramp = profile_rates(self.profiles, 23, 2)
        self.assertAlmostEqual(mainline.integral(0, 7200), 2546.5 + 866.3)
        self.assertAlmostEqual(ramp.integral(0, 7200), 341.4 + 124.6)
        with self.assertRaises(ValueError):
            profile_rates(self.profiles, 24, 1)
        with self.assertRaises(ValueError):
            profile_rates(self.profiles, 0, 0)

    def test_profile_simulation(self):
        mainline, ramp = profile_rates(self.profiles, 8, 1)
        result = simulate(
            Highway(), TrafficParameters(), duration=10, dt=0.1, seed=42,
            record_frames=False, highway_rate=mainline, ramp_rate=ramp,
        )
        self.assertGreater(len(result["vehicles"]), 0)
        self.assertEqual(result["times"][-1], 10)

    def test_workbook_arrival_counts_match_integral(self):
        tree = SeedTree(19)
        mainline, ramp = profile_rates(self.profiles, 8, 1)
        duration = 600
        replications = 100
        for rate, stream in ((mainline, "arrivals_highway"), (ramp, "arrivals_ramp")):
            counts = [
                len(generate_arrival_times_nhpp(
                    rate, rate.max_rate, duration, tree.rng(r, stream)
                ))
                for r in range(replications)
            ]
            expected = rate.integral(0, duration)
            self.assertLess(
                abs(np.mean(counts) - expected),
                5 * np.sqrt(expected / replications),
            )


if __name__ == "__main__":
    unittest.main()
