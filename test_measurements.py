import unittest
from dataclasses import replace

from config import MeasurementConfig
from measurements import TrafficMeasurements
from models import Highway, TrafficParameters, Vehicle
from simulation import simulate


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.highway = Highway()
        self.config = MeasurementConfig(
            detector_x_m=100, interval_s=10,
            breakdown_speed_kmh=50, breakdown_duration_s=20,
        )

    def test_crossings_intervals_and_breakdown(self):
        metrics = TrafficMeasurements(self.config, self.highway, 25)
        a = Vehicle(0, 110, 10, 1, "through", 0)
        b = Vehicle(1, 110, 10, 2, "through", 0)
        metrics.record_movement([a], [90], 0, 10, self.highway.end)
        metrics.record_movement([b], [90], 10, 20, self.highway.end)
        metrics.record_queue(0, 25, 2)
        result = metrics.results([a, b])
        first, second, last = result["intervals"]
        self.assertEqual(first["flow_veh_per_hour"], 360)
        self.assertEqual(first["time_mean_speed_kmh"], 36)
        self.assertEqual(first["lane_time_mean_speed_kmh"][1], 36)
        self.assertEqual(second["lane_counts"][2], 1)
        self.assertEqual(last["flow_veh_per_hour"], 0)
        self.assertIsNone(last["time_mean_speed_kmh"])
        self.assertEqual(last["mean_waiting_queue"], 2)
        self.assertTrue(result["breakdown_observed"])
        self.assertEqual(result["unfinished_travel_time_lower_bounds_s"], [25, 25])

    def test_boundary_and_completed_travel_time(self):
        metrics = TrafficMeasurements(self.config, self.highway, 20)
        car = Vehicle(0, 100, 10, 1, "through", 0)
        metrics.record_movement([car], [90], 9, 10, self.highway.end)
        car.x = self.highway.end + 5
        car.completed = True
        metrics.record_movement([car], [self.highway.end - 5], 10, 11, self.highway.end)
        result = metrics.results([car])
        self.assertEqual(result["intervals"][0]["count"], 0)
        self.assertEqual(result["intervals"][1]["count"], 1)
        self.assertEqual(result["completed_travel_times_s"], [10.5])
        self.assertEqual(result["unfinished_travel_time_lower_bounds_s"], [])

    def test_measurements_do_not_change_simulation(self):
        kwargs = dict(duration=30, dt=0.1, seed=7, record_frames=False)
        plain = simulate(self.highway, TrafficParameters(), **kwargs)
        measured = simulate(
            self.highway, TrafficParameters(), measurement_config=self.config, **kwargs
        )
        self.assertEqual(plain["vehicles"], measured["vehicles"])
        self.assertEqual(plain["queue_lengths"], measured["queue_lengths"])
        self.assertEqual(plain["average_speed_mps"], measured["average_speed_mps"])
        self.assertEqual(
            len(measured["measurements"]["completed_travel_times_s"]),
            len(measured["completed_vehicles"]),
        )

    def test_invalid_configuration(self):
        for config in (
            replace(self.config, detector_x_m=self.highway.entrance),
            replace(self.config, interval_s=0),
            replace(self.config, breakdown_duration_s=0),
            replace(self.config, ttc_thresholds_s=(1.5, 1.5)),
            replace(self.config, hard_braking_mps2=0),
        ):
            with self.assertRaises(ValueError):
                TrafficMeasurements(config, self.highway, 20)

    def test_safety_episodes_and_exposure(self):
        metrics = TrafficMeasurements(self.config, self.highway, 20)
        follower = Vehicle(0, 0, 20, 1, "through", 0)
        leader = Vehicle(1, 14.5, 10, 1, "through", 0)
        vehicles = [follower, leader]
        metrics.record_safety(vehicles, [25, 10], 1)
        metrics.record_safety(vehicles, [25, 10], 1)
        leader.x = 100
        metrics.record_safety(vehicles, [20, 10], 1)
        leader.x = 14.5
        metrics.record_safety(vehicles, [25, 10], 1)
        result = metrics.results(vehicles, admitted_count=2)
        self.assertEqual(result["minimum_ttc_s"], 1)
        self.assertEqual(result["near_miss_events_by_ttc_s"][1.5], 2)
        self.assertEqual(result["near_miss_events_per_1000_admitted"][1.5], 1000)
        self.assertEqual(result["hard_braking_events"], 2)

    def test_critical_ttc_threshold_is_inclusive(self):
        metrics = TrafficMeasurements(self.config, self.highway, 20)
        follower = Vehicle(0, 0, 20, 1, "through", 0)
        leader = Vehicle(1, 19.51, 10, 1, "through", 0)
        vehicles = [follower, leader]
        metrics.record_safety(vehicles, [20, 10], 1)
        self.assertEqual(metrics.ttc_counts[1.5], 0)
        leader.x = 19.5
        metrics.record_safety(vehicles, [20, 10], 1)
        self.assertEqual(metrics.ttc_counts[1.5], 1)

    def test_near_miss_counts_by_follower_and_leader_type(self):
        metrics = TrafficMeasurements(self.config, self.highway, 20)
        for follower_type in ("human", "av"):
            for leader_type in ("human", "av"):
                follower = Vehicle(0, 0, 20, 1, "through", 0, vehicle_type=follower_type)
                leader = Vehicle(1, 14.5, 10, 1, "through", 0, vehicle_type=leader_type)
                metrics.record_safety([follower, leader], [25, 10], 1)
                metrics.record_safety([], [], 1)
        result = metrics.results([])
        types = result["near_miss_events_by_vehicle_type"][1.5]
        self.assertEqual(types, {"human": {"human": 1, "av": 1},
                                 "av": {"human": 1, "av": 1}})
        self.assertEqual(result["near_miss_events_by_ttc_s"][1.5], 4)
        self.assertEqual(result["hard_braking_events_by_vehicle_type"],
                         {"human": 2, "av": 2})


if __name__ == "__main__":
    unittest.main()
