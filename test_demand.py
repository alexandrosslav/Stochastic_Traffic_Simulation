import unittest

import numpy as np
from scipy import stats

from config import SeedTree
from demand import PiecewiseConstantRate, generate_arrival_times_nhpp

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


if __name__ == "__main__":
    unittest.main()
