import unittest

import numpy as np

from models import DrivingParameters, Highway, TrafficParameters
from traffic import generate_vehicles


class VehicleParameterizationTests(unittest.TestCase):
    def test_driving_parameters_are_applied_to_generated_vehicles(self):
        parameters = DrivingParameters(
            time_headway=0.9,
            max_acceleration=2.0,
            comfortable_deceleration=3.0,
        )

        vehicles = generate_vehicles(
            Highway(),
            TrafficParameters(),
            highway_arrivals=[0.0],
            ramp_arrivals=[0.0],
            rng=np.random.default_rng(42),
            p=parameters,
        )

        self.assertEqual(len(vehicles), 2)
        for vehicle in vehicles:
            self.assertEqual(vehicle.time_headway, 0.9)
            self.assertEqual(vehicle.max_acceleration, 2.0)
            self.assertEqual(vehicle.comfortable_deceleration, 3.0)


if __name__ == "__main__":
    unittest.main()
