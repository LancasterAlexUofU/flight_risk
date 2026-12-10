import unittest
import numpy as np
from scipy.spatial.transform import RigidTransform as Tf, Rotation
from extract_lidar_lines import LineSegment
from line_map import LineMap
from scan_confidence import LineAssessment


def pose(yaw):
    return Tf.from_components(np.zeros(3), Rotation.from_euler('z', yaw, degrees=True))


def line(x):
    return LineSegment(np.array([x, -2., 0.]), np.array([x, 2., 0.]), 30, 0.01)


class ConfidenceTests(unittest.TestCase):
    def test_fixed_world_and_sensor_observations_remain_independent(self):
        a, b = LineAssessment(line(3), pose(0)), LineAssessment(line(5), pose(0))
        for label, angle in [('left', -25), ('right', 25)]:
            view = pose(angle)
            real = LineMap._project_wall(line(3), view, np.linalg.inv(view.rotation.as_matrix()[:2, :2]))
            readings = [real, line(5)]
            self.assertEqual(a.observe(label, readings, view), 'world')
            self.assertEqual(b.observe(label, readings, view), 'sensor')
        self.assertEqual((a.decision(), a.index), ('world_consistent', .75))
        self.assertEqual((b.decision(), b.index), ('sensor_fixed_suspect', .25))

    def test_missing_and_repeated_same_heading_do_not_prove_fake(self):
        a = LineAssessment(line(3), pose(0))
        self.assertEqual(a.observe('left', [], pose(-25)), 'unknown')
        for _ in range(10):
            self.assertEqual(a.observe('right', [line(3)], pose(25)), 'sensor')
        self.assertEqual(a.counts, (0, 1))
        self.assertEqual(a.decision(), 'unknown')
        self.assertAlmostEqual(a.index, 1 / 3)

    def test_ambiguous_and_no_turn_are_unknown(self):
        a = LineAssessment(line(3), pose(0))
        self.assertEqual(a.observe('left', [line(3)], pose(0)), 'unknown')
        v = pose(25)
        predicted = LineMap._project_wall(line(3), v, np.linalg.inv(v.rotation.as_matrix()[:2,:2]))
        self.assertEqual(a.observe('right', [line(3), predicted], v), 'unknown')
        self.assertEqual(a.index, .5)
        self.assertEqual(a.decision(), 'unknown')

if __name__ == '__main__':
    unittest.main()
