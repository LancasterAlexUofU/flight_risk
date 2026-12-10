import unittest

import numpy as np

from extract_lidar_lines import extract_lidar_lines
from make_lidar_attack_replays import _restore_missing_bearings, _synthetic_ranges


class ReplayGeometryTests(unittest.TestCase):
    def test_missing_returns_across_scan_seam(self):
        nominal = np.arange(750) * (2 * np.pi / 750)
        angles = nominal + 0.01
        ranges = np.ones(len(angles))
        missing = np.cos(nominal) > 0.5
        ranges[missing] = 0
        measured = np.where(missing, 0, angles)
        np.testing.assert_allclose(_restore_missing_bearings(measured, ranges), angles)

    def test_detector_recovers_sensor_frame_geometry(self):
        rng = np.random.default_rng(42)
        for phase in (0, np.pi / 4, np.pi / 2):
            angles = phase + np.arange(753) * (2 * np.pi / 753)
            for pattern, length, count in (("single", 10, 1), ("multiple", 5, 4)):
                with self.subTest(phase=phase, pattern=pattern):
                    ranges = _synthetic_ranges(angles, pattern, rng)
                    ranges[~np.isfinite(ranges)] = 0
                    lines = extract_lidar_lines(angles, ranges, distance_threshold_m=0.1)
                    self.assertEqual(len(lines), count)
                    for line in lines:
                        self.assertAlmostEqual(
                            np.linalg.norm(line.end - line.start), length, delta=0.2
                        )
