"""Regression tests for a four-wall box viewed during vehicle motion."""

import unittest

import numpy as np
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

from extract_lidar_lines import extract_lidar_lines
from extract_lidar_lines import LineSegment
from line_map import LineMap


class BoxLineMapTests(unittest.TestCase):
    angles = np.deg2rad(np.arange(360.0))
    walls = (
        (np.array([1.0, 0.0]), 10.0),
        (np.array([1.0, 0.0]), -10.0),
        (np.array([0.0, 1.0]), 10.0),
        (np.array([0.0, 1.0]), -10.0),
    )

    def test_stationary_scan_has_one_segment_per_wall_across_angle_seam(self):
        for yaw_deg in (0, 15, 30, 45, 60, 90, 135, 180):
            with self.subTest(yaw_deg=yaw_deg):
                angles = self.angles + np.deg2rad(yaw_deg)
                directions = np.column_stack([np.cos(angles), np.sin(angles)])
                with np.errstate(divide="ignore"):
                    ranges = np.min(6.0 / np.abs(directions), axis=1)
                lines = extract_lidar_lines(
                    self.angles,
                    ranges,
                    distance_threshold_m=0.1,
                    max_adjacent_gap_m=3.0,
                )
                self.assertEqual(len(lines), 4)

    def _simulate_scan(self, position: np.ndarray, yaw_rad: float):
        rotation = Rotation.from_euler("z", yaw_rad)
        pose = Tf.from_components(position, rotation)
        directions_local = np.column_stack(
            [np.cos(self.angles), np.sin(self.angles), np.zeros(len(self.angles))]
        )
        directions_world = rotation.apply(directions_local)
        ranges = np.full(len(self.angles), np.inf)

        for normal, wall_offset in self.walls:
            denominator = directions_world[:, :2] @ normal
            numerator = wall_offset - position[:2] @ normal
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = numerator / denominator
            ranges = np.minimum(ranges, np.where(distance > 0.0, distance, np.inf))

        ranges[~np.isfinite(ranges) | (ranges > 12.0)] = 0.0
        lines = extract_lidar_lines(
            self.angles,
            ranges,
            distance_threshold_m=0.1,
            max_adjacent_gap_m=3.0,
        )
        return pose, lines

    def _run_trajectory(self, poses: list[tuple[np.ndarray, float]]) -> tuple[int, int]:
        line_map = LineMap()
        peak_line_count = 0
        for position, yaw_rad in poses:
            pose, scan_lines = self._simulate_scan(position, yaw_rad)
            line_map.integrate(scan_lines, pose)
            peak_line_count = max(peak_line_count, len(line_map.lines_navigation))
        return peak_line_count, len(line_map.lines_navigation)

    def test_straight_flight_keeps_one_entry_per_wall(self):
        poses = [
            (np.array([-3.0 + i * 0.15, 0.0, 0.0]), 0.0)
            for i in range(40)
        ]
        peak, final = self._run_trajectory(poses)
        self.assertEqual(peak, 4)
        self.assertEqual(final, 4)

    def test_full_turn_keeps_one_entry_per_wall(self):
        poses = [
            (np.zeros(3), i * 2.0 * np.pi / 72)
            for i in range(72)
        ]
        peak, final = self._run_trajectory(poses)
        self.assertEqual(peak, 4)
        self.assertEqual(final, 4)

    def test_slightly_shifted_fragments_of_one_wall_are_consolidated(self):
        line_map = LineMap()
        line_map.lines_navigation = [
            LineSegment(
                np.array([-5.0, 6.0, 0.0]),
                np.array([5.0, 6.0, 0.0]),
                20,
                0.01,
            ),
            LineSegment(
                np.array([4.0, 6.45, 0.0]),
                np.array([-4.0, 5.65, 0.0]),
                16,
                0.01,
            ),
        ]
        line_map.observations = [3, 1]

        line_map._consolidate_map_lines()

        self.assertEqual(len(line_map.lines_navigation), 1)
        self.assertEqual(line_map.observations, [4])


if __name__ == "__main__":
    unittest.main()
