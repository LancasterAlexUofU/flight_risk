"""Experimental per-line comparison of world-fixed and sensor-fixed hypotheses.

This module does not command a vehicle or filter LiDAR. Results are geometric
indices, not calibrated probabilities; integrate only after live validation.
"""
from dataclasses import dataclass, field
import numpy as np
from line_map import LineMap, _line_metrics, _view_difference


def points_on_line(points, line, tolerance=0.18):
    """Identify points close to the finite observed segment, including ends."""
    start, end = line.start[:2], line.end[:2]
    delta = end - start
    length2 = float(delta @ delta)
    if length2 < 1e-9:
        return np.zeros(len(points), dtype=bool)
    t = np.clip((points - start) @ delta / length2, 0., 1.)
    return np.linalg.norm(points - (start + t[:, None] * delta), axis=1) <= tolerance


def select_line(lines, sensor_points, hit_mask):
    """Select the extracted segment containing the nearest corridor return."""
    indices = np.flatnonzero(hit_mask)
    if not len(indices):
        return None
    indices = indices[np.argsort(np.linalg.norm(sensor_points[indices], axis=1))]
    index = indices[0]
    for line_index, line in enumerate(lines):
        if points_on_line(sensor_points[index:index + 1], line)[0]:
            return line_index
    return None


@dataclass
class LineAssessment:
    anchor_sensor: object
    anchor_pose: object
    votes: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def observe(self, heading, lines, pose):
        """Record one aggregate vote per heading, replacing earlier votes.

        Only compare geometrically distinguishable hypotheses. Unmatched,
        occluded, or ambiguous observations provide no evidence.
        """
        horizontal = pose.rotation.as_matrix()[:2, :2]
        if abs(np.linalg.det(horizontal)) < 1e-6:
            self.votes[heading] = 'unknown'
            self.details = {'reason': 'singular horizontal transform'}
            return 'unknown'
        world = LineMap._transform_line(self.anchor_sensor, self.anchor_pose)
        expected = LineMap._project_wall(world, pose, np.linalg.inv(horizontal))
        if _view_difference(expected, self.anchor_sensor) < 1:
            self.votes[heading] = 'unknown'
            self.details = {'reason': 'viewpoint change does not separate hypotheses'}
            return 'unknown'

        def match(candidate, hypothesis):
            angle, offset, overlap, _ = _line_metrics(hypothesis, candidate)
            return angle <= np.deg2rad(8) and offset <= 0.3 and overlap >= 0.5

        world_indices = [i for i, line in enumerate(lines) if match(line, expected)]
        sensor_indices = [i for i, line in enumerate(lines) if match(line, self.anchor_sensor)]
        world_match, sensor_match = bool(world_indices), bool(sensor_indices)
        vote = ('world' if world_match and not sensor_match else
                'sensor' if sensor_match and not world_match else 'unknown')
        self.details = {'world_prediction': [expected.start.tolist(), expected.end.tolist()],
                        'world_match_indices': world_indices, 'sensor_match_indices': sensor_indices,
                        'reason': 'exclusive match' if vote != 'unknown' else 'both or neither hypothesis matched'}
        self.votes[heading] = vote
        return vote

    @property
    def counts(self):
        return (sum(v == 'world' for v in self.votes.values()),
                sum(v == 'sensor' for v in self.votes.values()))

    @property
    def index(self):
        """Smoothed geometric support index, not probability of reality."""
        world, sensor = self.counts
        return (1 + world) / (2 + world + sensor)

    def decision(self):
        """Require both left and right to agree; unknown never means fake."""
        left, right = self.votes.get('left'), self.votes.get('right')
        if left == right == 'world':
            return 'world_consistent'
        if left == right == 'sensor':
            return 'sensor_fixed_suspect'
        return 'unknown'
