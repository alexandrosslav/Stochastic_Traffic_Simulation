import unittest
from dataclasses import replace

import numpy as np

from config import AVConfig, MeasurementConfig
from idm import idm_acceleration
from models import DrivingParameters, Highway, TrafficParameters, Vehicle
from monte_carlo import run_replications
from simulation import move_vehicles, simulate
from traffic import assign_av_types


class AutonomousVehicleTests(unittest.TestCase):
    def test_zero_share_preserves_human_results(self):
        for sigma in (0.0, 0.1):
            kwargs = {
                "duration": 30, "seed": 13, "record_frames": True,
                "measurement_config": MeasurementConfig(),
                "p": DrivingParameters(
                    sigma=sigma, heterogeneous_drivers=True,
                    stochastic_lane_changes=True,
                ),
            }
            baseline = simulate(Highway(), TrafficParameters(), **kwargs)
            zero = simulate(
                Highway(), TrafficParameters(), av_config=AVConfig(share=0), **kwargs
            )
            self.assertEqual(baseline, zero)

    def test_av_marks_are_paired_and_bernoulli(self):
        def assigned(share):
            vehicles = [
                Vehicle(i, 0, 20, 1, "through", 0) for i in range(5000)
            ]
            assign_av_types(vehicles, AVConfig(share=share), 123)
            return vehicles

        low, high, repeat = assigned(0.2), assigned(0.8), assigned(0.2)
        self.assertEqual(low, repeat)
        low_ids = {v.id for v in low if v.vehicle_type == "av"}
        high_ids = {v.id for v in high if v.vehicle_type == "av"}
        self.assertTrue(low_ids < high_ids)
        self.assertLess(abs(len(low_ids) - 1000), 5 * np.sqrt(5000 * 0.2 * 0.8))
        for index in low_ids:
            self.assertEqual(low[index].time_headway, high[index].time_headway)
        self.assertTrue(all(0.8 <= v.time_headway <= 1.0 for v in low if v.id in low_ids))

    def test_av_noise_uses_av_sigma(self):
        car = Vehicle(0, 0, 10, 1, "through", 0, vehicle_type="av",
                      driver_noise_sigma=0.2)
        dt = 0.1
        expected = car.v + idm_acceleration(car, None) * dt
        expected += 0.2 * np.sqrt(dt) * np.random.default_rng(42).normal()
        move_vehicles([car], dt, Highway(), DrivingParameters(sigma=0),
                      np.random.default_rng(42))
        self.assertAlmostEqual(car.v, expected)

    def test_invalid_av_parameters(self):
        base = AVConfig(share=0.5)
        for av in (
            replace(base, share=-0.1), replace(base, share=float("nan")),
            replace(base, time_headway_s=0.05), replace(base, noise_sigma=-1),
            replace(base, share=0, time_headway_s=0.05),
        ):
            with self.assertRaises(ValueError):
                assign_av_types([], av, 42)

    def test_animation_frames_identify_human_and_av(self):
        result = simulate(
            Highway(), TrafficParameters(), duration=30, seed=7,
            record_frames=True, av_config=AVConfig(share=0.5),
        )
        frame_types = {
            car[6] for _, cars, _ in result["frames"] for car in cars
        }
        self.assertEqual(frame_types, {"human", "av"})

    def test_monte_carlo_forwards_av_configuration(self):
        av = AVConfig(share=1)
        summary = run_replications(
            Highway(), TrafficParameters(), n_runs=1, base_seed=7, duration=20,
            dt=0.1, max_workers=1, av_config=av,
        )[0]
        result = simulate(
            Highway(), TrafficParameters(), seed=summary.seed, duration=20,
            dt=0.1, record_frames=False, av_config=av,
        )
        self.assertTrue(all(v.vehicle_type == "av" for v in result["vehicles"]))
        self.assertEqual(summary.generated_vehicles, len(result["vehicles"]))
        self.assertAlmostEqual(summary.average_speed_kmh, result["average_speed_mps"] * 3.6)


if __name__ == "__main__":
    unittest.main()
