"""Regression tests for mandatory gap seeking and cooperative braking.

Run from the repository root: python -m unittest -v test_mandatory_lane_changes
"""
import unittest
from dataclasses import replace

from models import DrivingParameters, Highway, Vehicle
from idm import idm_acceleration
from lane_changing import (
    LaneIndex, can_change_lane, desired_lane, merge_requests,
    merging_acceleration, seeking_merge
)
from simulation import move_vehicles


def vehicle(vid, x, lane, route, speed=25.0):
    return Vehicle(id=vid, x=x, v=speed, lane=lane,
                   route=route, arrival_time=0.0)


class MandatoryLaneChangeTests(unittest.TestCase):
    def setUp(self):
        self.road = Highway()
        self.p = DrivingParameters()

    def test_entering_and_exiting_seek_correct_lane(self):
        entering = vehicle(0, 100, 0, "entering")
        exiting = vehicle(1, -100, 3, "exiting")
        self.assertTrue(seeking_merge(entering, self.road, self.p))
        self.assertTrue(seeking_merge(exiting, self.road, self.p))
        self.assertEqual(desired_lane(entering, self.road), 1)
        self.assertEqual(desired_lane(exiting, self.road), 2)
        exiting.lane = 1
        self.assertFalse(seeking_merge(exiting, self.road, self.p))

    def test_no_seeking_in_final_decision_zone(self):
        exiting = vehicle(0, self.road.exit - 50, 2, "exiting")
        self.assertFalse(seeking_merge(exiting, self.road, self.p))

    def test_exit_requests_correct_follower(self):
        exiting = vehicle(0, 100, 3, "exiting")
        follower = vehicle(1, 80, 2, "through")
        wrong_lane = vehicle(2, 80, 1, "through")
        cars = [exiting, follower, wrong_lane]
        idx = LaneIndex(cars)
        self.assertEqual(merge_requests(cars, self.road, self.p, idx),
                         {follower.id: exiting})
        self.assertEqual(merge_requests(cars, self.road, self.p, idx,
                                        entering_only=True), {})

    def test_gap_seeking_adjusts_exiting_driver_speed(self):
        exiting = vehicle(0, 100, 3, "exiting")
        # A nearby leader in the target lane is slower. Braking improves
        # the projected front gap while ordinary IDM sees a free road.
        leader = vehicle(1, 110, 2, "through", speed=20.0)
        cars = [exiting, leader]
        normal_a = idm_acceleration(exiting, None)
        chosen_a = merging_acceleration(exiting, cars, self.road,
                                        self.p, normal_a, LaneIndex(cars))
        self.assertLess(chosen_a, normal_a)
        self.assertGreaterEqual(chosen_a, -self.p.merge_deceleration)

    def test_cooperative_braking_for_exiting_vehicle(self):
        def step(cooperate):
            exiting = vehicle(0, 100, 3, "exiting", speed=20)
            follower = vehicle(1, 80, 2, "through", speed=25)
            p = replace(self.p, active_gap_seeking=False,
                        cooperative_braking=cooperate, sigma=0.0)
            move_vehicles([exiting, follower], 0.1, self.road, p)
            return follower.v
        self.assertLess(step(True), step(False))

    def test_safe_and_unsafe_target_gaps(self):
        exiting = vehicle(0, 100, 3, "exiting")
        leader = vehicle(1, 180, 2, "through")
        follower = vehicle(2, 20, 2, "through")
        cars = [exiting, leader, follower]
        self.assertTrue(can_change_lane(exiting, 2, cars, self.road, self.p))
        follower.x = 96  # physical overlap with the proposed vehicle
        self.assertFalse(can_change_lane(exiting, 2, cars, self.road, self.p))
        follower.x = 90  # clear bumpers but excessive required braking
        self.assertFalse(can_change_lane(exiting, 2, cars, self.road, self.p))


if __name__ == "__main__":
    unittest.main()
