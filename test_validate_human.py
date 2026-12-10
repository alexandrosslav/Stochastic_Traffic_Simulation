import unittest

from scipy import stats

from config import MeasurementConfig
from diagnose_human import summarize
from models import Highway, TrafficParameters
from simulation import simulate
from validate_human import mean_interval, paired_comparison


class HumanValidationTests(unittest.TestCase):
    def test_t_interval(self):
        mean, low, high = mean_interval([1, 2, 3], 0.95)
        expected_margin = stats.t.ppf(0.975, 2) / 3**0.5
        self.assertAlmostEqual(mean, 2)
        self.assertAlmostEqual(low, 2 - expected_margin)
        self.assertAlmostEqual(high, 2 + expected_margin)

    def test_paired_comparison_and_degenerate_case(self):
        mean, low, high, p_value = paired_comparison([1, 3, 5], [2, 5, 8], 0.95)
        self.assertEqual(mean, 2)
        self.assertLess(low, mean)
        self.assertGreater(high, mean)
        self.assertAlmostEqual(p_value, stats.ttest_1samp([1, 2, 3], 0).pvalue)
        _, _, _, p_value = paired_comparison([1, 2], [2, 3], 0.95)
        self.assertIsNone(p_value)

    def test_invalid_samples(self):
        with self.assertRaises(ValueError):
            mean_interval([1], 0.95)
        with self.assertRaises(ValueError):
            mean_interval([1, float("nan")], 0.95)
        with self.assertRaises(ValueError):
            paired_comparison([1, 2], [1], 0.95)

    def test_diagnostic_summary_preserves_vehicle_accounting(self):
        result = simulate(
            Highway(), TrafficParameters(), duration=30, seed=7,
            record_frames=False, measurement_config=MeasurementConfig(),
        )
        sample = summarize(result)
        generated = sample["generated_mainline"] + sample["generated_ramp"]
        self.assertEqual(generated, len(result["vehicles"]))
        self.assertEqual(
            generated,
            sample["waiting_mainline"] + sample["waiting_ramp"]
            + sample["pending"] + sample["active"] + sample["completed"],
        )
        self.assertEqual(
            sample["waiting_mainline"],
            sum(sample[f"waiting_lane_{lane}"] for lane in (1, 2, 3)),
        )


if __name__ == "__main__":
    unittest.main()
