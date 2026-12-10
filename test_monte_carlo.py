import unittest
from unittest.mock import patch

from monte_carlo import _run_replication
from models import DrivingParameters, Highway, TrafficParameters, Vehicle


class ReplicationSummaryTests(unittest.TestCase):
    def test_desired_direction_ratio_uses_only_completed_vehicles(self):
        def vehicle(identifier, route, **flags):
            return Vehicle(
                id=identifier,
                x=0.0,
                v=0.0,
                lane=2,
                route=route,
                arrival_time=0.0,
                **flags,
            )

        correct = vehicle(1, "through", completed=True)
        missed_exit = vehicle(2, "exiting", missed_exit=True, completed=True)
        failed_merge = vehicle(3, "entering", failed_merge=True, completed=True)
        incomplete_error = vehicle(4, "exiting", missed_exit=True)
        results = {
            "vehicles": [correct, missed_exit, failed_merge, incomplete_error],
            "completed_vehicles": [correct, missed_exit, failed_merge],
            "active_counts": [1],
            "queue_lengths": [0],
            "average_speed_mps": 10.0,
        }

        with patch("monte_carlo.simulate", return_value=results):
            summary = _run_replication(
                (Highway(), TrafficParameters(), DrivingParameters(), 10.0, 0.1, 42)
            )

        self.assertAlmostEqual(summary.desired_direction_exit_ratio, 1 / 3)

    def test_desired_direction_ratio_is_missing_without_completions(self):
        results = {
            "vehicles": [],
            "completed_vehicles": [],
            "active_counts": [0],
            "queue_lengths": [0],
            "average_speed_mps": None,
        }

        with patch("monte_carlo.simulate", return_value=results):
            summary = _run_replication(
                (Highway(), TrafficParameters(), DrivingParameters(), 10.0, 0.1, 42)
            )

        self.assertIsNone(summary.desired_direction_exit_ratio)


if __name__ == "__main__":
    unittest.main()
