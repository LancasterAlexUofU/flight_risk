"""Persistent 2-D line map and scan-to-map consistency scoring."""

from dataclasses import dataclass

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


@dataclass
class LineScanScore:
    raw_error: float
    orientation_error_rad: float
    offset_error_m: float
    overlap_error: float
    unmatched_fraction: float
    matches: list[LineMatch]
    predicted_sensor: list[LineSegment]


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
    union = max(a_interval[1], b_interval[1]) - min(a_interval[0], b_interval[0])
    overlap = intersection / union if union > 1e-9 else 0.0
    gap = max(
        0.0, max(a_interval[0], b_interval[0]) - min(a_interval[1], b_interval[1])
    )
    return _orientation_error(a, b), offset, overlap, gap


class LineMap:
    """Running-average global line map with current-scan consistency scores.

    Coordinates in the map are the first two navigation-frame axes (NED x/y).
    Input scan segments are in sensor-frame [forward, right] coordinates.
    """

    def __init__(
        self,
        *,
        max_match_distance_m: float = 0.75,
        max_along_line_gap_m: float = 12.0,
        max_sensor_range_m: float = 12.0,
        max_orientation_error_rad: float = np.deg2rad(25),
        orientation_scale_rad: float = np.deg2rad(10),
        offset_scale_m: float = 0.15,
        overlap_weight: float = 1.0,
        unmatched_weight: float = 1.0,
    ):
        self.lines_navigation: list[LineSegment] = []
        self.observations: list[int] = []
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
    def _from_xy(line: LineSegment) -> LineSegment:
        return LineSegment(
            np.asarray(line.start),
            np.asarray(line.end),
            line.point_count,
            line.rms_error_m,
        )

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
            incoming.start, incoming.end = incoming.end.copy(), incoming.start.copy()

        total_count = stored_count + incoming_count
        direction = old_direction * stored_count + new_direction * incoming_count
        direction /= max(np.linalg.norm(direction), 1e-9)

        old_mid = (stored.start + stored.end) / 2
        new_mid = (incoming.start + incoming.end) / 2
        midpoint = (old_mid * stored_count + new_mid * incoming_count) / total_count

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

    def _consolidate_map_lines(self) -> None:
        """Merge duplicate/adjacent map fragments on the same physical wall."""
        i = 0
        while i < len(self.lines_navigation):
            j = i + 1
            while j < len(self.lines_navigation):
                angle, offset, _, gap = _line_metrics(
                    self.lines_navigation[i], self.lines_navigation[j]
                )
                if (
                    angle <= self.max_orientation_error_rad
                    and offset <= self.max_match_distance_m
                    and gap <= self.max_along_line_gap_m
                ):
                    self._merge_geometry(
                        self.lines_navigation[i],
                        self.lines_navigation[j],
                        self.observations[i],
                        self.observations[j],
                    )
                    self.observations[i] += self.observations[j]
                    del self.lines_navigation[j]
                    del self.observations[j]
                else:
                    j += 1
            i += 1

    def predict_sensor(self, tf_n_s: Tf) -> list[LineSegment]:
        """Express only currently visible map segments in the sensor frame."""
        return [line for _, line in self._predict_sensor_indexed(tf_n_s)]

    def _predict_sensor_indexed(self, tf_n_s: Tf) -> list[tuple[int, LineSegment]]:
        """Return visible predictions together with their persistent map IDs."""
        visible = []
        for map_index, line in enumerate(self.lines_navigation):
            local = self._transform_line(line, tf_n_s.inv())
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

    def compare(self, scan_lines: list[LineSegment], tf_n_s: Tf) -> LineScanScore:
        indexed_predictions = self._predict_sensor_indexed(tf_n_s)
        predicted = [line for _, line in indexed_predictions]
        candidates = []
        for _, (map_i, prior) in enumerate(indexed_predictions):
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
                        + along_gap / self.max_along_line_gap_m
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
            matches.append(LineMatch(map_i, scan_i, angle, offset, overlap))

        total = max(len(predicted), len(scan_lines), 1)
        unmatched_fraction = (
            len(predicted) + len(scan_lines) - 2 * len(matches)
        ) / total
        if matches:
            angles = np.array([m.orientation_error_rad for m in matches])
            offsets = np.array([m.offset_error_m for m in matches])
            overlaps = np.array([m.overlap_fraction for m in matches])
            orientation_error = float(np.mean(angles / self.orientation_scale_rad))
            offset_error = float(np.mean(offsets / self.offset_scale_m))
            overlap_error = float(np.mean(1.0 - overlaps))
        else:
            orientation_error = offset_error = 0.0
            overlap_error = 0.0
        raw_error = (
            orientation_error
            + offset_error
            + self.overlap_weight * overlap_error
            + self.unmatched_weight * unmatched_fraction
        )
        return LineScanScore(
            raw_error,
            orientation_error,
            offset_error,
            overlap_error,
            unmatched_fraction,
            matches,
            predicted,
        )

    def integrate(self, scan_lines: list[LineSegment], tf_n_s: Tf) -> None:
        """Add unseen lines; average line geometry and union observed extents."""
        if not self.lines_navigation:
            for line in scan_lines:
                self.lines_navigation.append(
                    self._from_xy(self._transform_line(line, tf_n_s))
                )
                self.observations.append(1)
            self._consolidate_map_lines()
            return

        # Reuse the same one-to-one geometric association used for scoring.
        score = self.compare(scan_lines, tf_n_s)
        matched_scan = set()
        for match in score.matches:
            global_line = self._from_xy(
                self._transform_line(scan_lines[match.scan_index], tf_n_s)
            )
            stored = self.lines_navigation[match.map_index]
            count = self.observations[match.map_index]
            self._merge_geometry(stored, global_line, count)
            self.observations[match.map_index] += 1
            matched_scan.add(match.scan_index)
        for i, line in enumerate(scan_lines):
            if i not in matched_scan:
                self.lines_navigation.append(
                    self._from_xy(self._transform_line(line, tf_n_s))
                )
                self.observations.append(1)
        self._consolidate_map_lines()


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
