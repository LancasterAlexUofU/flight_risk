"""Synthetic scan tests; these do not run ArduPilot or verify vehicle control."""
import unittest
import numpy as np
from extract_lidar_lines import extract_lidar_lines
from line_map import LineMap
from scan_confidence import LineAssessment, points_on_line, select_line
from test_line_map_trajectories import ANGLES, pose_at, raycast


def scan(pose, walls, spoof=False):
    ranges = raycast(walls, pose)
    if spoof:
        f = np.cos(ANGLES)
        with np.errstate(divide='ignore', invalid='ignore'):
            attack = np.where((f > 0) & (np.abs(3 * np.tan(ANGLES)) <= 5), 3 / f, np.inf)
        ranges = np.where(np.isfinite(attack), np.where(ranges > 0, np.minimum(ranges, attack), attack), ranges)
        ranges[ranges > 12] = 0
    lines = extract_lidar_lines(ANGLES, ranges, distance_threshold_m=.1, max_adjacent_gap_m=.35)
    return ranges, lines


def selected(ranges, lines):
    pts = ranges[:, None] * np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
    hits = (ranges > 0) & (pts[:, 0] > 0) & (pts[:, 0] <= 4) & (np.abs(pts[:, 1]) <= .8)
    return select_line(lines, pts, hits)


class ScenarioTests(unittest.TestCase):
    def run_case(self, walls, spoof, expected):
        base = pose_at()
        ranges, lines = scan(base, walls, spoof)
        idx = selected(ranges, lines)
        self.assertIsNotNone(idx)
        assessment = LineAssessment(lines[idx], base)
        for heading, angle in [('left', -25), ('right', 25)]:
            view = pose_at(yaw=angle)
            for _ in range(3):
                _, lines = scan(view, walls, spoof)
                assessment.observe(heading, lines, view)
            self.assertEqual(len(assessment.votes), 1 if heading == 'left' else 2)
        self.assertEqual(assessment.decision(), expected)
        return assessment

    def test_real_wall(self):
        a = self.run_case([((3, -5), (3, 5)), ((-6, -6), (-6, 6))], False, 'world_consistent')
        self.assertEqual(a.counts, (2, 0))
        self.assertEqual(a.index, .75)

    def test_sensor_fixed_wall(self):
        a = self.run_case([((8, -8), (8, 8))], True, 'sensor_fixed_suspect')
        self.assertEqual(a.counts, (0, 2))
        self.assertEqual(a.index, .25)

    def test_clear_route_has_no_guard_hit(self):
        ranges, lines = scan(pose_at(), [((8, -5), (8, 5))])
        self.assertIsNone(selected(ranges, lines))

    def test_point_mask_is_finite_and_spatial(self):
        ranges, lines = scan(pose_at(), [((8, -8), (8, 8))], True)
        line = lines[selected(ranges, lines)]
        pts = np.array([[3, 0], [3.1, 0], [4, 0], [3, 8.]])
        self.assertEqual(points_on_line(pts, line).tolist(), [True, True, False, False])

if __name__ == '__main__':
    unittest.main()
