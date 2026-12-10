from dataclasses import dataclass

import numpy as np


@dataclass
class LineSegment:
    start: np.ndarray  # shape (2,), [forward_m, right_m]
    end: np.ndarray  # shape (2,), [forward_m, right_m]
    point_count: int
    rms_error_m: float


def _endpoint_distances(
    points: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """Perpendicular distances from points to the infinite endpoint line."""
    direction = end - start
    length = np.linalg.norm(direction)

    if length < 1e-9:
        return np.linalg.norm(points - start, axis=1)

    relative = points - start

    # Magnitude of the 2-D cross product divided by line length.
    return (
        np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0]) / length
    )


def _fit_line_tls(points: np.ndarray) -> LineSegment:
    """Fit a line using total least squares / PCA."""
    centroid = points.mean(axis=0)

    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    direction = vh[0]  # Unit vector along the best-fit line.

    normal = np.array([-direction[1], direction[0]])
    residuals = np.abs((points - centroid) @ normal)

    # Use the first and last projected extents as segment endpoints.
    projections = (points - centroid) @ direction
    start = centroid + projections.min() * direction
    end = centroid + projections.max() * direction

    return LineSegment(
        start=start,
        end=end,
        point_count=len(points),
        rms_error_m=float(np.sqrt(np.mean(residuals**2))),
    )


def _recursive_split(
    points: np.ndarray,
    start_index: int,
    end_index: int,
    distance_threshold_m: float,
    min_points: int,
) -> list[tuple[int, int]]:
    """Return inclusive index ranges for initially accepted line segments."""
    point_count = end_index - start_index + 1
    if point_count < min_points:
        return []

    segment_points = points[start_index : end_index + 1]
    distances = _endpoint_distances(
        segment_points,
        points[start_index],
        points[end_index],
    )

    split_offset = int(np.argmax(distances))
    max_distance = distances[split_offset]
    split_index = start_index + split_offset

    # This whole point range is sufficiently straight.
    if max_distance <= distance_threshold_m:
        return [(start_index, end_index)]

    # Avoid an invalid recursion where a split occurs at an endpoint.
    if split_index == start_index or split_index == end_index:
        return []

    return _recursive_split(
        points,
        start_index,
        split_index,
        distance_threshold_m,
        min_points,
    ) + _recursive_split(
        points,
        split_index,
        end_index,
        distance_threshold_m,
        min_points,
    )


def _extract_cluster_lines(
    points: np.ndarray,
    distance_threshold_m: float,
    min_points: int,
    min_length_m: float,
    circular: bool = False,
) -> list[LineSegment]:
    """Split, merge, then TLS-refit one contiguous lidar cluster."""
    if circular:
        # The first and last returns are neighbors. Their short, noisy chord
        # gives split-and-merge an unstable initial direction. Start at an
        # extremity and split the closed contour across a long chord instead.
        first = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
        points = np.roll(points, -first, axis=0)
        opposite = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
        points = np.vstack((points, points[0]))
        index_ranges = _recursive_split(
            points, 0, opposite, distance_threshold_m, min_points
        ) + _recursive_split(
            points, opposite, len(points) - 1, distance_threshold_m, min_points
        )
    else:
        index_ranges = _recursive_split(
            points, 0, len(points) - 1, distance_threshold_m, min_points
        )

    if not index_ranges:
        return []

    # Merge consecutive split segments when their combined points still
    # describe one line within the same threshold.
    merged_ranges: list[tuple[int, int]] = []
    current_start, current_end = index_ranges[0]

    for next_start, next_end in index_ranges[1:]:
        candidate_points = points[current_start : next_end + 1]
        candidate_line = _fit_line_tls(candidate_points)

        candidate_distances = _endpoint_distances(
            candidate_points,
            candidate_line.start,
            candidate_line.end,
        )

        if np.max(candidate_distances) <= distance_threshold_m:
            current_end = next_end
        else:
            merged_ranges.append((current_start, current_end))
            current_start, current_end = next_start, next_end

    merged_ranges.append((current_start, current_end))

    line_points = [points[start : end + 1] for start, end in merged_ranges]
    if circular and len(line_points) > 1:
        # The same wall may occupy both ends of a complete revolution.
        seam_points = np.vstack([line_points[-1], line_points[0]])
        seam_line = _fit_line_tls(seam_points)
        seam_distances = _endpoint_distances(
            seam_points, seam_line.start, seam_line.end
        )
        if np.max(seam_distances) <= distance_threshold_m:
            line_points = [seam_points, *line_points[1:-1]]

    lines = []

    for segment_points in line_points:
        line = _fit_line_tls(segment_points)

        line_length_m = np.linalg.norm(line.end - line.start)

        if line.point_count >= min_points and line_length_m >= min_length_m:
            lines.append(line)

    return lines


def extract_lidar_lines(
    angles_rad: np.ndarray,
    ranges_m: np.ndarray,
    confidences: np.ndarray | None = None,
    *,
    distance_threshold_m: float = 0.05,
    min_points: int = 8,
    min_length_m: float = 0.25,
    max_adjacent_gap_m: float | None = 0.35,
) -> list[LineSegment]:
    """
    Extract 2-D Cartesian line segments from one ordered lidar scan.

    Angles are body-frame angles:
        0 rad = forward
        positive = right / clockwise

    Points with zero range, non-finite range, or zero confidence are ignored.
    """
    angles_rad = np.asarray(angles_rad, dtype=np.float64)
    ranges_m = np.asarray(ranges_m, dtype=np.float64)

    if angles_rad.shape != ranges_m.shape:
        raise ValueError("angles_rad and ranges_m must have the same shape")

    valid = np.isfinite(angles_rad) & np.isfinite(ranges_m) & (ranges_m > 0.0)

    if confidences is not None:
        confidences = np.asarray(confidences)
        if confidences.shape != ranges_m.shape:
            raise ValueError("confidences and ranges_m must have the same shape")

        valid &= confidences > 0

    # Cartesian body-FRD ground-plane coordinates:
    # x = forward, y = right.
    points = np.column_stack(
        (
            ranges_m * np.cos(angles_rad),
            ranges_m * np.sin(angles_rad),
        )
    )

    # Form separate clusters. Never fit a line through an invalid reading
    # or a large jump between neighboring lidar rays.
    clusters: list[np.ndarray] = []
    current_cluster: list[np.ndarray] = []

    previous_point: np.ndarray | None = None

    for point, is_valid in zip(points, valid, strict=True):
        if not is_valid:
            if current_cluster:
                clusters.append(np.asarray(current_cluster))
                current_cluster = []

            previous_point = None
            continue

        is_gap = (
            previous_point is not None
            and max_adjacent_gap_m is not None
            and np.linalg.norm(point - previous_point) > max_adjacent_gap_m
        )

        if is_gap and current_cluster:
            clusters.append(np.asarray(current_cluster))
            current_cluster = []

        current_cluster.append(point)
        previous_point = point

    if current_cluster:
        clusters.append(np.asarray(current_cluster))

    # A 360-degree scan is circular: the last and first rays are adjacent.
    # Join their clusters when the spatial gap says they belong to the same
    # surface (commonly a wall crossing the 0/360-degree angle seam).
    seam_connected = (
        len(clusters) > 1
        and valid[0]
        and valid[-1]
        and max_adjacent_gap_m is not None
        and np.linalg.norm(clusters[-1][-1] - clusters[0][0]) <= max_adjacent_gap_m
    )
    if seam_connected:
        seam_cluster = np.vstack([clusters[-1], clusters[0]])
        clusters = [seam_cluster, *clusters[1:-1]]

    single_circular_cluster = (
        len(clusters) == 1
        and valid[0]
        and valid[-1]
        and max_adjacent_gap_m is not None
        and np.linalg.norm(clusters[0][-1] - clusters[0][0]) <= max_adjacent_gap_m
    )

    lines: list[LineSegment] = []

    for index, cluster in enumerate(clusters):
        if len(cluster) < min_points:
            continue

        lines.extend(
            _extract_cluster_lines(
                cluster,
                distance_threshold_m=distance_threshold_m,
                min_points=min_points,
                min_length_m=min_length_m,
                circular=index == 0 and single_circular_cluster and not seam_connected,
            )
        )

    return lines
