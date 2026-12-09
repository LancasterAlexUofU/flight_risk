"""Persistent 2-D line map and scan-to-map consistency scoring."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import RigidTransform as Tf

from extract_lidar_lines import LineSegment


@dataclass
class LineMatch:
    map_index: int
    scan_index: int
    orientation_error_rad: float
    offset_error_m: float
    overlap_fraction: float
    wall_id: int


@dataclass
class ScanLineEvidence:
    """One vote per informative historical viewpoint for a current segment."""

    supporting_views: int = 0
    conflicting_views: int = 0

    @property
    def support(self):
        return self.supporting_views / (self.supporting_views + self.conflicting_views + 1)

    @property
    def conflict(self):
        return self.conflicting_views / (self.supporting_views + self.conflicting_views + 1)


@dataclass
class ScanView:
    pose: Tf
    horizontal_inverse: np.ndarray
    lines: list[LineSegment]
    directions: np.ndarray
    ranges: np.ndarray


@dataclass
class LineScanScore:
    raw_error: float
    orientation_error_rad: float
    offset_error_m: float
    overlap_error: float
    unmatched_fraction: float
    matches: list[LineMatch]
    predicted_sensor: list[LineSegment]

    # Stable IDs and ray evidence refer to the map before this scan.
    merged_wall_ids: list[int] = field(default_factory=list, init=False)
    unexplained_fraction: float = field(default=0.0, init=False)
    fragments: list[LineMatch] = field(default_factory=list)
    predicted_ids: list[int] = field(default_factory=list)
    contradicted_ids: set[int] = field(default_factory=set)
    supported_ids: set[int] = field(default_factory=set)
    informative_failures: set[int] = field(default_factory=set)
    verified_ids: set[int] = field(default_factory=set)
    disagreement: float | None = None
    learning_paused: bool = False
    sustained_disagreement: float = 0.0
    scan_line_evidence: list[ScanLineEvidence] = field(default_factory=list)


@dataclass
class WallTrack:
    id: int
    line: LineSegment
    anchor_pose: Tf
    anchor_sensor: LineSegment
    mean_squared_offset_m2: float = 0.0
    observations: int = 1
    verified_views: int = 0
    contradictions: int = 0
    last_seen: int = 0

    @property
    def motion_confidence(self) -> float:
        """Bounded evidence index; zero means no verified viewpoint change."""
        return self.verified_views / (self.verified_views + 3 + self.contradictions)


def _distance_to_segment(line: LineSegment, origin: np.ndarray) -> float:
    start = line.start[:2]
    delta = line.end[:2] - start
    fraction = np.clip((origin - start) @ delta / max(delta @ delta, 1e-12), 0, 1)
    return float(np.linalg.norm(start + fraction * delta - origin))


def _view_difference(a: LineSegment, b: LineSegment) -> float:
    """Change in supporting line angle and signed distance from the sensor."""
    da, db = _direction(a), _direction(b)
    if np.dot(da, db) < 0:
        db = -db
    na, nb = np.array([-da[1], da[0]]), np.array([-db[1], db[0]])
    offset = abs(a.start[:2] @ na - b.start[:2] @ nb)
    return max(_orientation_error(a, b) / np.deg2rad(8), offset / 0.4)


def _ray_evidence(line, directions, ranges, tolerance):
    """Count measured returns ending on or passing through a finite wall."""
    d = _direction(line)
    normal = np.array([-d[1], d[0]])
    projection = directions @ normal
    distance = np.divide(
        line.start[:2] @ normal,
        projection,
        out=np.full(len(ranges), np.inf),
        where=abs(projection) > 1e-6,
    )
    with np.errstate(invalid="ignore"):
        along = distance * (directions @ d) - line.start[:2] @ d
    length = np.linalg.norm(line.end[:2] - line.start[:2])
    interior = (distance > 0) & (along > 0.03) & (along < length - 0.03)
    # Compare perpendicular offsets so grazing rays tolerate normal fit error.
    residual = (ranges[interior] - distance[interior]) * abs(projection[interior])
    return np.count_nonzero(abs(residual) <= tolerance), np.count_nonzero(
        residual > tolerance
    )


def _direction(line: LineSegment) -> np.ndarray:
    delta = line.end[:2] - line.start[:2]
    length = np.linalg.norm(delta)
    return delta / length if length > 1e-9 else np.array([1.0, 0.0])


def _orientation_error(a: LineSegment, b: LineSegment) -> float:
    da, db = _direction(a), _direction(b)
    # Absolute dot product makes a line orientation invariant to endpoint order.
    return float(np.arccos(np.clip(abs(np.dot(da, db)), -1.0, 1.0)))


def _line_metrics(a: LineSegment, b: LineSegment) -> tuple[float, float, float, float]:
    """Return orientation, perpendicular offset, overlap, and along-line gap."""
    direction = _direction(a)
    normal = np.array([-direction[1], direction[0]])
    midpoint_a = (a.start[:2] + a.end[:2]) / 2
    midpoint_b = (b.start[:2] + b.end[:2]) / 2
    offset = abs(float(np.dot(midpoint_b - midpoint_a, normal)))

    a_interval = sorted(
        [float(np.dot(a.start[:2], direction)), float(np.dot(a.end[:2], direction))]
    )
    b_interval = sorted(
        [float(np.dot(b.start[:2], direction)), float(np.dot(b.end[:2], direction))]
    )
    intersection = max(
        0.0, min(a_interval[1], b_interval[1]) - max(a_interval[0], b_interval[0])
    )
    shorter = min(a_interval[1] - a_interval[0], b_interval[1] - b_interval[0])
    overlap = intersection / shorter if shorter > 1e-9 else 0.0
    gap = max(
        0.0, max(a_interval[0], b_interval[0]) - min(a_interval[1], b_interval[1])
    )
    return _orientation_error(a, b), offset, overlap, gap


class LineMap:
    """Rolling navigation-frame wall tracks with pre-update scan diagnostics.

    Coordinates in the map are the first two navigation-frame axes (NED x/y).
    Input scan segments are in sensor-frame [forward, right] coordinates.
    """

    def __init__(
        self,
        *,
        max_match_distance_m: float = 0.75,
        max_along_line_gap_m: float = 0.45,
        max_sensor_range_m: float = 12.0,
        max_tracks: int = 96,
        max_orientation_error_rad: float = np.deg2rad(25),
        orientation_scale_rad: float = np.deg2rad(10),
        offset_scale_m: float = 0.15,
        overlap_weight: float = 1.0,
        unmatched_weight: float = 1.0,
    ):
        if max_tracks < 1 or max_sensor_range_m <= 0:
            raise ValueError("capacity and sensor range must be positive")
        self.tracks: list[WallTrack] = []
        self.max_tracks = max_tracks
        self.scan_number = 0
        self.scan_views: deque[ScanView] = deque(maxlen=12)
        self.distinct_pairs: set[tuple[int, int]] = set()
        self.pending: list[tuple[int, LineSegment]] = []
        self.next_id = 0
        self.sustained_disagreement = 0.0
        self.max_match_distance_m = max_match_distance_m
        self.max_along_line_gap_m = max_along_line_gap_m
        self.max_sensor_range_m = max_sensor_range_m
        self.max_orientation_error_rad = max_orientation_error_rad
        self.orientation_scale_rad = orientation_scale_rad
        self.offset_scale_m = offset_scale_m
        self.overlap_weight = overlap_weight
        self.unmatched_weight = unmatched_weight

    @staticmethod
    def _transform_line(line: LineSegment, transform: Tf) -> LineSegment:
        points = np.vstack([line.start, line.end])
        if points.shape[1] == 2:
            points = np.column_stack([points, np.zeros(2)])
        endpoints = transform.apply(points)
        return LineSegment(
            endpoints[0], endpoints[1], line.point_count, line.rms_error_m
        )

    @staticmethod
    def _project_wall(line, pose, horizontal_inverse):
        # The wall is vertical. Its intersection with the current scan plane
        # has the same navigation XY even when the sensor altitude changes.
        ends = np.stack((line.start[:2], line.end[:2]))
        local = (ends - pose.translation[:2]) @ horizontal_inverse.T
        local = np.column_stack((local, np.zeros(2)))
        return LineSegment(local[0], local[1], line.point_count, line.rms_error_m)

    @property
    def lines_navigation(self):
        return [track.line for track in self.tracks]

    @property
    def observations(self):
        return [track.observations for track in self.tracks]

    @staticmethod
    def _merge_geometry(
        stored: LineSegment,
        incoming: LineSegment,
        stored_count: int,
        incoming_count: int = 1,
    ) -> None:
        """Average line direction/position and union the two segment extents."""
        old_direction = _direction(stored)
        new_direction = _direction(incoming)
        if np.dot(old_direction, new_direction) < 0:
            new_direction = -new_direction

        # Long, newly resolved faces constrain orientation much more precisely
        # than a distant sliver repeatedly seen from one place.
        old_length = np.linalg.norm(stored.end[:2] - stored.start[:2])
        new_length = np.linalg.norm(incoming.end[:2] - incoming.start[:2])
        old_weight = stored_count * old_length**2
        new_weight = incoming_count * new_length**2
        direction = old_direction * old_weight + new_direction * new_weight
        direction /= max(np.linalg.norm(direction), 1e-9)

        old_mid = (stored.start + stored.end) / 2
        new_mid = (incoming.start + incoming.end) / 2
        midpoint = (old_mid * old_weight + new_mid * new_weight) / max(
            old_weight + new_weight, 1e-12
        )

        projections = np.array(
            [
                np.dot(stored.start[:2] - midpoint[:2], direction),
                np.dot(stored.end[:2] - midpoint[:2], direction),
                np.dot(incoming.start[:2] - midpoint[:2], direction),
                np.dot(incoming.end[:2] - midpoint[:2], direction),
            ]
        )
        stored.start = midpoint.copy()
        stored.end = midpoint.copy()
        stored.start[:2] += projections.min() * direction
        stored.end[:2] += projections.max() * direction
        stored.start[2] = stored.end[2] = midpoint[2]

    def predict_sensor(self, tf_n_s: Tf) -> list[LineSegment]:
        """Express range-clipped predictions in the current sensor frame."""
        return [line for _, line in self._predict_sensor_indexed(tf_n_s)]

    def _predict_sensor_indexed(self, tf_n_s: Tf) -> list[tuple[int, LineSegment]]:
        """Pair each range-clipped prediction with its pre-update track index."""
        visible = []
        horizontal = tf_n_s.rotation.as_matrix()[:2, :2]
        if abs(np.linalg.det(horizontal)) < 1e-6:
            return visible
        inverse = np.linalg.inv(horizontal)
        for map_index, track in enumerate(self.tracks):
            local = self._project_wall(track.line, tf_n_s, inverse)
            clipped = self._clip_to_sensor_range(local)
            if clipped is not None:
                visible.append((map_index, clipped))
        return visible

    def _clip_to_sensor_range(self, line: LineSegment) -> LineSegment | None:
        """Clip a 2-D segment to the lidar's circular range boundary."""
        start, delta = line.start[:2], line.end[:2] - line.start[:2]
        a = float(np.dot(delta, delta))
        if a < 1e-12:
            return line if np.linalg.norm(start) <= self.max_sensor_range_m else None
        b = 2.0 * float(np.dot(start, delta))
        c = float(np.dot(start, start) - self.max_sensor_range_m**2)
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0:
            return None
        root = np.sqrt(discriminant)
        lower = max(0.0, (-b - root) / (2.0 * a))
        upper = min(1.0, (-b + root) / (2.0 * a))
        if lower > upper:
            return None
        start_3d, end_3d = line.start.copy(), line.end.copy()
        start_3d[:2] = line.start[:2] + lower * delta
        end_3d[:2] = line.start[:2] + upper * delta
        return LineSegment(start_3d, end_3d, line.point_count, line.rms_error_m)

    def compare(
        self,
        scan_lines: list[LineSegment],
        tf_n_s: Tf,
        *,
        angles_rad=None,
        ranges_m=None,
    ) -> LineScanScore:
        indexed_predictions = self._predict_sensor_indexed(tf_n_s)
        predicted = [line for _, line in indexed_predictions]
        candidates = []
        for map_i, prior in indexed_predictions:
            for scan_i, observed in enumerate(scan_lines):
                angle, offset, overlap, along_gap = _line_metrics(prior, observed)
                if (
                    angle <= self.max_orientation_error_rad
                    and offset <= self.max_match_distance_m
                    and along_gap <= self.max_along_line_gap_m
                ):
                    cost = (
                        angle / self.orientation_scale_rad
                        + offset / self.offset_scale_m
                        + (1.0 - overlap)
                        + along_gap / max(self.max_along_line_gap_m, 1e-9)
                    )
                    candidates.append((cost, map_i, scan_i, angle, offset, overlap))

        matches: list[LineMatch] = []
        used_map: set[int] = set()
        used_scan: set[int] = set()
        for _, map_i, scan_i, angle, offset, overlap in sorted(candidates):
            if map_i in used_map or scan_i in used_scan:
                continue
            used_map.add(map_i)
            used_scan.add(scan_i)
            matches.append(
                LineMatch(map_i, scan_i, angle, offset, overlap, self.tracks[map_i].id)
            )

        primary = {m.map_index: scan_lines[m.scan_index] for m in matches}
        fragments = []
        for _, map_i, scan_i, angle, offset, overlap in sorted(candidates):
            if scan_i in used_scan or overlap < 0.5:
                continue
            # A gap between two returns is already explained when the stored
            # wall spans it. Compare the two current fits for lateral separation.
            relative_angle, lateral, _, _ = _line_metrics(
                primary[map_i], scan_lines[scan_i]
            )
            if relative_angle <= np.deg2rad(8) and lateral <= min(
                0.18, self.max_match_distance_m
            ):
                fragments.append(
                    LineMatch(
                        map_i, scan_i, angle, offset, overlap, self.tracks[map_i].id
                    )
                )
                used_scan.add(scan_i)

        total = max(len(predicted) + len(scan_lines), 1)
        unmatched_fraction = (
            len(predicted) + len(scan_lines) - 2 * len(matches) - len(fragments)
        ) / total
        associated = matches + fragments
        if associated:
            angles = np.array([m.orientation_error_rad for m in associated])
            offsets = np.array([m.offset_error_m for m in associated])
            overlaps = np.array([m.overlap_fraction for m in associated])
            orientation_error = float(np.mean(angles))
            offset_error = float(np.mean(offsets))
            overlap_error = float(np.mean(1.0 - overlaps))
        else:
            orientation_error = offset_error = 0.0
            overlap_error = 0.0
        raw_error = (
            orientation_error / self.orientation_scale_rad
            + offset_error / self.offset_scale_m
            + self.overlap_weight * overlap_error
            + self.unmatched_weight * unmatched_fraction
        )
        score = LineScanScore(
            raw_error,
            orientation_error,
            offset_error,
            overlap_error,
            unmatched_fraction,
            matches,
            predicted,
            fragments,
        )

        score.unexplained_fraction = (len(scan_lines) - len(used_scan)) / max(
            len(scan_lines), 1
        )
        score.predicted_ids = [self.tracks[i].id for i, _ in indexed_predictions]
        score.scan_line_evidence = self._scan_line_evidence(scan_lines, tf_n_s)
        if (angles_rad is None) != (ranges_m is None):
            raise ValueError("provide both angles_rad and ranges_m")
        if ranges_m is not None:
            angles = np.asarray(angles_rad)
            ranges = np.asarray(ranges_m)
            if angles.shape != ranges.shape or angles.ndim != 1:
                raise ValueError("expected equal-length ray angle and range vectors")
            valid = (
                np.isfinite(angles) & (ranges > 0) & (ranges <= self.max_sensor_range_m)
            )
            directions = np.column_stack((np.cos(angles[valid]), np.sin(angles[valid])))
            for i, prior in indexed_predictions:
                hits, through = _ray_evidence(
                    prior, directions, ranges[valid], self.max_match_distance_m
                )
                if through >= 3 and through > hits:
                    score.contradicted_ids.add(self.tracks[i].id)
                elif hits >= 3:
                    score.supported_ids.add(self.tracks[i].id)

        horizontal = tf_n_s.rotation.as_matrix()[:2, :2]
        inverse = np.linalg.inv(horizontal) if indexed_predictions else None
        for match in matches:
            track = self.tracks[match.map_index]
            observed = scan_lines[match.scan_index]
            verdict = self._view_verdict(track, observed, tf_n_s, inverse)
            if verdict < 0:
                score.informative_failures.add(track.id)
            elif verdict > 0:
                score.verified_ids.add(track.id)
        # Association can break entirely during a turn. Check whether the old
        # sensor-frame segment is still present where motion should have moved it.
        for i, _ in indexed_predictions:
            if i in used_map:
                continue
            track = self.tracks[i]
            for observed in scan_lines:
                angle, offset, overlap, _ = _line_metrics(track.anchor_sensor, observed)
                if (
                    angle < np.deg2rad(3)
                    and offset < self.offset_scale_m
                    and overlap >= 0.75
                    and self._view_verdict(track, observed, tf_n_s, inverse) < 0
                ):
                    score.informative_failures.add(track.id)
                    break
        failures = score.contradicted_ids | score.informative_failures
        # Use the best available reference cohort. Newly spawned fragments
        # cannot outvote walls that already survived changes of viewpoint.
        visible = set(score.predicted_ids)
        established = {
            t.id for t in self.tracks if t.id in visible and t.verified_views >= 2
        }
        reference = established or visible
        matched_ids = {m.wall_id for m in matches}
        evaluated = reference & (failures | matched_ids | score.supported_ids)
        score.sustained_disagreement = self.sustained_disagreement
        if evaluated:
            score.disagreement = len(failures & evaluated) / len(evaluated)
            score.sustained_disagreement = (
                0.85 * self.sustained_disagreement + 0.15 * score.disagreement
            )
            coherent_conflict = bool(
                established or score.informative_failures & reference
            )
            score.learning_paused = (
                coherent_conflict
                and len(reference) >= 2
                and (
                    (len(failures & reference) >= 2 and score.disagreement >= 0.5)
                    or score.sustained_disagreement > 0.5
                )
            )
        return score

    def _scan_line_evidence(self, lines, pose):
        evidence = [ScanLineEvidence() for _ in lines]
        if abs(np.linalg.det(pose.rotation.as_matrix()[:2, :2])) < 1e-6:
            return evidence
        for observed, votes in zip(lines, evidence):
            world = self._transform_line(observed, pose)
            for view in self.scan_views:
                expected = self._project_wall(world, view.pose, view.horizontal_inverse)
                if _view_difference(expected, observed) < 1:
                    continue
                expected = self._clip_to_sensor_range(expected)
                if expected is None:
                    continue
                hits, through = _ray_evidence(
                    expected, view.directions, view.ranges, self.max_match_distance_m
                )
                # A fitted line prevents a few rays crossing an unrelated face
                # at a corner from corroborating the whole segment.
                aligned = self._has_matching_span(
                    expected, view.lines, np.deg2rad(8), 2 * self.offset_scale_m
                )
                if aligned and through <= hits:
                    votes.supporting_views += 1
                elif through >= 3 and through >= 2 * hits:
                    votes.conflicting_views += 1
                elif not aligned and self._has_matching_span(
                    observed, view.lines, np.deg2rad(2), self.offset_scale_m / 2
                ):
                    # The old scan contains this same sensor-relative return
                    # although its world-fixed prediction was distinguishable.
                    votes.conflicting_views += 1
        return evidence

    @staticmethod
    def _has_matching_span(line, candidates, angle_limit, offset_limit):
        length = np.linalg.norm(line.end[:2] - line.start[:2])
        for candidate in candidates:
            angle, offset, overlap, _ = _line_metrics(line, candidate)
            if angle > angle_limit or offset > offset_limit or overlap < 0.5:
                continue
            candidate_length = np.linalg.norm(candidate.end[:2] - candidate.start[:2])
            if overlap * candidate_length >= 0.5 * length:
                return True
        return False

    def _remember_scan_view(self, lines, pose, angles_rad, ranges_m):
        horizontal = pose.rotation.as_matrix()[:2, :2]
        if abs(np.linalg.det(horizontal)) < 1e-6:
            return
        for view in self.scan_views:
            distance = np.linalg.norm(view.pose.translation[:2] - pose.translation[:2])
            rotation = (view.pose.rotation.inv() * pose.rotation).magnitude()
            if distance < 0.4 and rotation < np.deg2rad(8):
                return
        angles = np.asarray([] if angles_rad is None else angles_rad)
        ranges = np.asarray([] if ranges_m is None else ranges_m)
        valid = np.isfinite(angles) & (ranges > 0) & (ranges <= self.max_sensor_range_m)
        if not lines and not np.any(valid):
            return
        directions = np.column_stack((np.cos(angles[valid]), np.sin(angles[valid])))
        self.scan_views.append(
            ScanView(pose, np.linalg.inv(horizontal), list(lines), directions, ranges[valid])
        )

    def _view_verdict(self, track, observed, pose, horizontal_inverse):
        # Compare two hypotheses at the same viewpoint: a fixed world wall
        # versus an unchanged sensor observation. Only a distinguishable
        # prediction that better explains the new observation earns evidence.
        anchor_world = self._transform_line(track.anchor_sensor, track.anchor_pose)
        expected = self._project_wall(anchor_world, pose, horizontal_inverse)
        if _view_difference(expected, track.anchor_sensor) < 1:
            return 0
        fixed_error = _view_difference(expected, observed)
        static_error = _view_difference(track.anchor_sensor, observed)
        if fixed_error <= 1.5 and fixed_error + 0.25 < static_error:
            return 1
        if static_error + 0.25 < fixed_error:
            return -1
        return 0

    def _merge_overlapping_tracks(self, score, same_scan):
        """Keep the older ID when both fitted walls explain the same span."""
        kept = []
        live = {t.id for t in self.tracks}
        self.distinct_pairs = {
            (a, b) for a, b in self.distinct_pairs if a in live and b in live
        }
        for track in self.tracks:
            for prior in kept:
                if max(track.last_seen, prior.last_seen) != self.scan_number:
                    continue
                pair = (prior.id, track.id)
                if prior.id in same_scan and track.id in same_scan:
                    _, separation, shared, _ = _line_metrics(
                        same_scan[prior.id], same_scan[track.id]
                    )
                    if (
                        shared > 0.25
                        and separation > 0.18
                        and _line_metrics(same_scan[track.id], same_scan[prior.id])[1]
                        > 0.18
                    ):
                        self.distinct_pairs.add(pair)
                if pair in self.distinct_pairs:
                    continue
                angle, offset, overlap, _ = _line_metrics(prior.line, track.line)
                if (
                    angle > np.deg2rad(6)
                    or offset > min(0.6, self.max_match_distance_m)
                    or overlap < 0.45
                ):
                    continue
                # Check the offset from both directions for long skewed fragments.
                if _line_metrics(track.line, prior.line)[1] > min(
                    0.6, self.max_match_distance_m
                ):
                    continue
                self._merge_geometry(
                    prior.line,
                    track.line,
                    min(prior.observations, 50),
                    min(track.observations, 50),
                )
                if track.verified_views > prior.verified_views:
                    prior.anchor_pose, prior.anchor_sensor = (
                        track.anchor_pose,
                        track.anchor_sensor,
                    )
                    prior.verified_views = track.verified_views
                prior.observations = max(prior.observations, track.observations)
                prior.last_seen = max(prior.last_seen, track.last_seen)
                for a, b in tuple(self.distinct_pairs):
                    if track.id in (a, b):
                        other = b if a == track.id else a
                        self.distinct_pairs.add(tuple(sorted((prior.id, other))))
                score.merged_wall_ids.append(track.id)
                break
            else:
                kept.append(track)
        self.tracks = kept

    def integrate(
        self, scan_lines, tf_n_s, *, angles_rad=None, ranges_m=None
    ) -> LineScanScore:
        """Score the pre-update map, retain the local window, then learn."""
        self.scan_number += 1
        origin = tf_n_s.translation[:2]
        self.tracks = [
            t
            for t in self.tracks
            if _distance_to_segment(t.line, origin) <= 2 * self.max_sensor_range_m
        ]
        if not self.tracks:
            self.sustained_disagreement = 0.0
        score = self.compare(
            scan_lines, tf_n_s, angles_rad=angles_rad, ranges_m=ranges_m
        )
        self.sustained_disagreement = score.sustained_disagreement
        self._remember_scan_view(scan_lines, tf_n_s, angles_rad, ranges_m)
        if (
            score.learning_paused
            or abs(np.linalg.det(tf_n_s.rotation.as_matrix()[:2, :2])) < 1e-6
        ):
            return score
        failures = score.contradicted_ids | score.informative_failures
        for t in self.tracks:
            if t.id in failures:
                t.contradictions += 1
        same_scan = {}
        for match in score.matches:
            track = self.tracks[match.map_index]
            if track.id in failures:
                continue
            observed = scan_lines[match.scan_index]
            if track.id in score.verified_ids:
                track.verified_views = min(track.verified_views + 1, 32)
                track.anchor_pose = tf_n_s
                track.anchor_sensor = observed
            track.contradictions = max(0, track.contradictions - 1)
            same_scan[track.id] = observed
            world = self._transform_line(observed, tf_n_s)
            self._merge_geometry(track.line, world, min(track.observations, 50))
            track.mean_squared_offset_m2 += (
                match.offset_error_m**2 - track.mean_squared_offset_m2
            ) / min(track.observations, 50)
            track.observations += 1
            track.last_seen = self.scan_number

        for fragment in score.fragments:
            track = self.tracks[fragment.map_index]
            if track.id in same_scan:
                world = self._transform_line(scan_lines[fragment.scan_index], tf_n_s)
                self._merge_geometry(track.line, world, min(track.observations, 50))
        self.tracks = [
            t
            for t in self.tracks
            if t.contradictions < (6 if t.verified_views >= 2 else 3)
        ]
        self.pending = [
            (n, wall) for n, wall in self.pending if self.scan_number - n <= 3
        ]
        used = {m.scan_index for m in score.matches + score.fragments}
        for i, observed in enumerate(scan_lines):
            if i in used:
                continue
            world = self._transform_line(observed, tf_n_s)
            # A single scan can split one wall into multiple segments.
            for track in self.tracks:
                if track.id not in same_scan:
                    continue
                angle, offset, _, gap = _line_metrics(same_scan[track.id], observed)
                if (
                    angle <= self.max_orientation_error_rad
                    and offset <= min(0.18, self.max_match_distance_m)
                    and gap <= self.max_along_line_gap_m
                ):
                    self._merge_geometry(track.line, world, min(track.observations, 50))
                    break
            else:
                # Give an ambiguous displaced return another revolution to
                # repeat before allocating an ID next to an existing wall.
                ambiguous = False
                for track in self.tracks:
                    angle, offset, overlap, _ = _line_metrics(track.line, world)
                    if (
                        angle < np.deg2rad(12)
                        and overlap >= 0.45
                        and offset < 1.5 * self.max_match_distance_m
                    ):
                        ambiguous = True
                        break
                if ambiguous:
                    for j, (seen, pending) in enumerate(self.pending):
                        angle, offset, overlap, _ = _line_metrics(pending, world)
                        if (
                            seen < self.scan_number
                            and angle < np.deg2rad(8)
                            and offset < 0.2
                            and overlap >= 0.45
                        ):
                            self.pending.pop(j)
                            break
                    else:
                        if len(self.pending) < self.max_tracks:
                            self.pending.append((self.scan_number, world))
                        continue
                if len(self.tracks) >= self.max_tracks:
                    stale = [
                        t
                        for t in self.tracks
                        if not t.verified_views and t.last_seen < self.scan_number - 2
                    ]
                    if not stale:
                        continue
                    evicted = min(stale, key=lambda t: t.last_seen)
                    self.tracks = [t for t in self.tracks if t.id != evicted.id]
                self.tracks.append(
                    WallTrack(
                        self.next_id,
                        world,
                        tf_n_s,
                        observed,
                        last_seen=self.scan_number,
                    )
                )
                same_scan[self.next_id] = observed
                self.next_id += 1
        self._merge_overlapping_tracks(score, same_scan)
        return score


class HealthyScoreBaseline:
    """Welford running statistics; call update only for trusted scans."""

    def __init__(self, min_std: float = 0.05):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_std = min_std

    @property
    def std(self) -> float:
        return max(float(np.sqrt(self.m2 / max(self.count - 1, 1))), self.min_std)

    def update(self, raw_error: float) -> None:
        self.count += 1
        delta = raw_error - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (raw_error - self.mean)

    def z_score(self, raw_error: float) -> float:
        return (raw_error - self.mean) / self.std
