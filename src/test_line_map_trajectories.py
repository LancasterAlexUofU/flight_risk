"""Deterministic headless tests using first returns from finite world segments."""

import unittest

import numpy as np
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

from extract_lidar_lines import LineSegment, extract_lidar_lines
from line_map import LineMap

ANGLES = np.deg2rad(np.arange(0, 360, 0.5))
BOX = [((-6, -6), (6, -6)), ((6, -6), (6, 6)), ((6, 6), (-6, 6)), ((-6, 6), (-6, -6))]
STREET = [((0, -7), (0, -2)), ((0, -2), (8, -2)), ((0, 2), (0, 7)), ((0, 2), (8, 2))]


def pose_at(x=0, y=0, yaw=0):
    return Tf.from_components([x, y, 0], Rotation.from_euler("z", yaw, degrees=True))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def raycast(walls, pose):
    rays = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros_like(ANGLES)))
    rays = pose.rotation.apply(rays)[:, :2]
    ranges = np.full(len(rays), np.inf)
    for start, end in walls:
        edge = np.subtract(end, start)
        delta = start - pose.translation[:2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(delta, edge) / cross(rays, edge)
            u = cross(delta, rays) / cross(rays, edge)
        hit = (t > 0) & (u >= 0) & (u <= 1)
        ranges[hit] = np.minimum(ranges[hit], t[hit])
    return np.where(ranges <= 12, ranges, 0)


def feed(mapper, walls, pose, measurement_pose=None):
    ranges = raycast(walls, pose if measurement_pose is None else measurement_pose)
    lines = extract_lidar_lines(ANGLES, ranges, distance_threshold_m=0.1)
    return mapper.integrate(lines, pose, angles_rad=ANGLES, ranges_m=ranges)


def line(start, end):
    return LineSegment(
        np.array(start, dtype=float), np.array(end, dtype=float), 12, 0.01
    )


class TrajectoryTests(unittest.TestCase):
    def test_current_lines_get_separate_viewpoint_votes(self):
        mapper = LineMap()
        real = ((4, -2), (4, 2))
        for x in (0, 0.5, 1, 1.5):
            ranges = raycast([real, ((-4, -4), (-4, 4))], pose_at(x))
            stationary = line((4 - x, -2), (4 - x, 2))
            for _ in range(3):
                score = mapper.integrate(
                    [stationary], pose_at(x), angles_rad=ANGLES, ranges_m=ranges
                )
                if x == 0:
                    self.assertEqual(score.scan_line_evidence[0].support, 0)
                    self.assertEqual(score.scan_line_evidence[0].conflict, 0)
        # A newly seen segment lies in space traversed by earlier rays.
        # Its neighbor still receives all four votes for the fixed world wall.
        current = [line((-3, -1), (-3, 1)), line((2, -2), (2, 2))]
        score = mapper.compare(current, pose_at(2))
        conflict, support = score.scan_line_evidence
        self.assertEqual((conflict.conflicting_views, conflict.supporting_views), (4, 0))
        self.assertEqual((support.supporting_views, support.conflicting_views), (4, 0))
        self.assertAlmostEqual(conflict.conflict, 0.8)
        self.assertAlmostEqual(support.support, 0.8)

    def test_occluded_or_unseen_segment_has_no_scan_evidence(self):
        mapper = LineMap()
        feed(mapper, BOX, pose_at())
        score = mapper.compare([line((7, -1), (7, 1))], pose_at(1))
        evidence = score.scan_line_evidence[0]
        self.assertEqual((evidence.support, evidence.conflict), (0, 0))

    def test_hold_and_turn(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                mapper = LineMap()
                start = pose_at(0.5, -0.4)
                ranges = raycast(BOX, start)
                stationary = extract_lidar_lines(ANGLES, ranges)
                for _ in range(100):
                    mapper.integrate(
                        stationary, start, angles_rad=ANGLES, ranges_m=ranges
                    )
                self.assertEqual([t.verified_views for t in mapper.tracks], [0] * 4)
                history = []
                for yaw in range(5, 361, 5):
                    score = feed(
                        mapper, BOX, pose_at(0.5, -0.4, yaw), start if frozen else None
                    )
                    history.append(score.sustained_disagreement)
                    if not frozen:
                        self.assertEqual([t.id for t in mapper.tracks], [0, 1, 2, 3])
                if frozen:
                    self.assertGreater(np.median(history), 0.45)
                    self.assertGreater(history[-1], 0.25)
                    self.assertEqual([t.id for t in mapper.tracks], [0, 1, 2, 3])
                    self.assertLess(
                        max(t.motion_confidence for t in mapper.tracks), 0.4
                    )
                else:
                    self.assertLess(max(history), 0.05)
                    self.assertGreater(
                        min(t.motion_confidence for t in mapper.tracks), 0.8
                    )

    def test_city_approach(self):
        for yaw in (0, 27, 83, 171):
            with self.subTest(yaw=yaw):
                mapper = LineMap()
                feed(mapper, STREET, pose_at(-16, yaw=yaw))
                self.assertFalse(mapper.tracks)
                for x in np.arange(-12, 0, 0.25):
                    score = feed(mapper, STREET, pose_at(x, yaw=yaw))
                    self.assertLess(score.sustained_disagreement, 0.15)
                self.assertEqual(len(mapper.tracks), 4)
                for start, end in STREET:
                    d = np.subtract(end, start)
                    d = d / np.linalg.norm(d)
                    candidates = [
                        t
                        for t in mapper.tracks
                        if max(
                            abs(cross(p[:2] - start, d))
                            for p in (t.line.start, t.line.end)
                        )
                        < 0.15
                        and np.linalg.norm(
                            (t.line.start[:2] + t.line.end[:2]) / 2
                            - (np.add(start, end) / 2)
                        )
                        < 2.5
                    ]
                    self.assertEqual(len(candidates), 1, (yaw, start, end))

    def test_occlusion_then_rays_through_a_premature_wall(self):
        mapper = LineMap()
        pose = pose_at()
        mapper.integrate([line((3, -0.7), (3.2, 0.7))], pose)
        angles = np.deg2rad(np.arange(-9, 10))
        for _ in range(8):
            mapper.integrate(
                [], pose, angles_rad=angles, ranges_m=np.full(len(angles), 2)
            )
        self.assertEqual(mapper.tracks[0].contradictions, 0)
        for _ in range(3):
            mapper.integrate(
                [], pose, angles_rad=angles, ranges_m=np.full(len(angles), 7)
            )
        self.assertFalse(mapper.tracks)

    def test_long_facade_refines_a_previously_repeated_skewed_fragment(self):
        mapper = LineMap()
        fragment = line((4.95, -0.25), (5.05, 0.25))
        for _ in range(60):
            mapper.integrate([fragment], pose_at())
        mapper.integrate([line((5, -4), (5, 4))], pose_at())
        (wall,) = mapper.tracks
        self.assertEqual(wall.id, 0)
        self.assertLess(
            max(abs(wall.line.start[0] - 5), abs(wall.line.end[0] - 5)), 0.15
        )

    def test_fixed_extent_and_changing_angular_size(self):
        mapper = LineMap()
        mapper.integrate([line((8, -2), (8, 2))], pose_at())
        for x in (0, 2, 4, 6):
            (predicted,) = mapper.predict_sensor(pose_at(x))
            self.assertAlmostEqual(np.linalg.norm(predicted.end - predicted.start), 4)
            angle = np.arctan2(predicted.end[1], predicted.end[0])
            self.assertAlmostEqual(angle, np.arctan2(2, 8 - x))

    def test_vertical_wall_prediction_from_a_tilted_sensor_after_climbing(self):
        mapper = LineMap()
        mapper.integrate([line((5, -3), (5, 3))], pose_at())
        tilted = Tf.from_components(
            [1, 0, -5], Rotation.from_euler("y", 25, degrees=True)
        )
        (predicted,) = mapper.predict_sensor(tilted)
        self.assertAlmostEqual(predicted.start[0], 4 / np.cos(np.deg2rad(25)))
        self.assertAlmostEqual(predicted.end[1], 3)

    def test_slide_parallel_to_featureless_wall(self):
        mapper = LineMap()
        for x in range(5):
            mapper.integrate([line((-3, 3), (3, 3))], pose_at(x))
        self.assertEqual(len(mapper.tracks), 1)
        self.assertEqual(mapper.tracks[0].motion_confidence, 0)

    def test_separated_fragments_share_one_known_wall(self):
        mapper = LineMap()
        mapper.integrate([line((4, -4), (4, 4))], pose_at())
        pieces = [line((4.1, -4), (4.1, -1)), line((4.1, 1), (4.1, 4))]
        score = mapper.integrate(pieces, pose_at())
        self.assertEqual([t.id for t in mapper.tracks], [0])
        self.assertEqual(len(score.fragments), 1)
        self.assertEqual(mapper.tracks[0].observations, 2)
        self.assertEqual(score.unexplained_fraction, 0)

    def test_one_displaced_return_expires(self):
        mapper = LineMap()
        wall = line((4, -2), (4, 2))
        mapper.integrate([wall], pose_at())
        mapper.integrate([line((5, -2), (5, 2))], pose_at())
        self.assertEqual(len(mapper.pending), 1)
        for _ in range(4):
            mapper.integrate([wall], pose_at())
        self.assertFalse(mapper.pending)
        self.assertEqual([t.id for t in mapper.tracks], [0])

    def test_distinct_walls_in_one_scan_keep_separate_ids(self):
        mapper = LineMap()
        pieces = [line((0, 2), (3, 2)), line((0, 2.5), (3, 2.5)), line((5, 2), (8, 2))]
        for _ in range(4):
            mapper.integrate(pieces, pose_at())
        self.assertEqual([t.id for t in mapper.tracks], [0, 1, 2])

    def test_two_premature_walls_can_be_corrected_together(self):
        mapper = LineMap()
        pieces = [line((2, 1), (4, 1)), line((2, -1), (4, -1))]
        for _ in range(2):
            mapper.integrate(pieces, pose_at())
        for _ in range(4):
            mapper.integrate(
                [], pose_at(), angles_rad=ANGLES, ranges_m=np.full(len(ANGLES), 8)
            )
        self.assertFalse(mapper.tracks)

    def test_motion_lag(self):
        mapper = LineMap()
        for step in range(30):
            x = step * 0.12
            score = feed(mapper, BOX, pose_at(x), pose_at(max(0, x - 0.48)))
            self.assertEqual(len(mapper.tracks), 4)
        self.assertLess(score.sustained_disagreement, 0.1)

    def test_range_eviction_and_capacity(self):
        mapper = LineMap(max_tracks=3)
        wall = line((1, 0), (11, 0))
        mapper.integrate([wall], pose_at())
        mapper.integrate([], pose_at(34))
        self.assertEqual(len(mapper.tracks), 1)
        mapper.integrate([], pose_at(36))
        self.assertFalse(mapper.tracks)
        mapper.integrate([wall], pose_at())
        self.assertEqual(mapper.tracks[0].id, 1)
        for _ in range(12):
            mapper.integrate([line((0, y), (2, y)) for y in range(1, 11)], pose_at())
            self.assertLessEqual(len(mapper.tracks), 3)


if __name__ == "__main__":
    unittest.main()
