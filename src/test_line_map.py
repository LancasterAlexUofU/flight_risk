"""Live LD06 demo: compare each scan with the pose-predicted global line map."""

import argparse
import csv
import socket
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
from scipy.spatial.transform import RigidTransform as Tf

from extract_lidar_lines import extract_lidar_lines
from get_pose import PoseClient
from line_map import LineMap
from motion_baseline import MotionConditionedBaseline
from parse_ld06_packet import parse_ld06_packet


def _draw_lines(ax, lines, *, color, label):
    for i, line in enumerate(lines):
        ax.plot(
            [line.start[1], line.end[1]],
            [line.start[0], line.end[0]],
            color=color,
            linewidth=2,
            label=label if i == 0 else None,
        )


def _scan_colors(value: str) -> list[str]:
    colors = [color.strip() for color in value.split(",")]
    if not colors or any(not color for color in colors):
        raise argparse.ArgumentTypeError("provide comma-separated Matplotlib colors")
    for color in colors:
        try:
            rgba = to_rgba(color)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid scan line color: {color}") from exc
        if rgba == to_rgba("tab:blue"):
            raise argparse.ArgumentTypeError(
                "scan line colors cannot include tab:blue (predicted lines)"
            )
    return colors


def _deskew_scan(
    angles_deg: np.ndarray,
    ranges_m: np.ndarray,
    poses_n_s: list[Tf],
    pose_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Tf]:
    """Move each packet's points into the sensor frame at scan midpoint."""
    angles_rad = np.deg2rad(angles_deg)
    points_sensor = np.column_stack(
        [
            ranges_m * np.cos(angles_rad),
            ranges_m * np.sin(angles_rad),
            np.zeros_like(ranges_m),
        ]
    )
    midpoint_pose = poses_n_s[len(poses_n_s) // 2]
    points_navigation = np.empty_like(points_sensor)
    for pose_index, pose in enumerate(poses_n_s):
        packet_points = pose_indices == pose_index
        points_navigation[packet_points] = pose.apply(points_sensor[packet_points])
    points_mid_sensor = midpoint_pose.inv().apply(points_navigation)

    corrected_ranges = np.linalg.norm(points_mid_sensor[:, :2], axis=1)
    corrected_angles = np.arctan2(points_mid_sensor[:, 1], points_mid_sensor[:, 0])
    return corrected_angles, corrected_ranges, midpoint_pose


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan-line-colors",
        type=_scan_colors,
        default=_scan_colors(
            "tab:orange,tab:green,tab:red,tab:purple,"
            "tab:brown,tab:pink,tab:olive,tab:cyan"
        ),
        metavar="COLORS",
        help="comma-separated Matplotlib colors, one per scan line (cycles if needed)",
    )
    args = parser.parse_args()
    pose_client = PoseClient()
    line_map = LineMap()
    baseline = MotionConditionedBaseline()
    current_angles: list[float] = []
    current_ranges: list[float] = []
    current_poses: list[Tf] = []
    current_pose_indices: list[int] = []
    previous_angle = None
    seen_wrap = False
    displayed = 0
    baseline_scans = 30
    map_freeze_after_scans = 30
    map_update_error_limit = 0.5
    plot_every_n_scans = 3
    output_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir.mkdir(exist_ok=True)
    baseline_path = output_dir / "line_error_baseline.json"
    if baseline_path.exists():
        baseline = MotionConditionedBaseline.load(baseline_path)
        print(f"Loaded motion baseline from {baseline_path}", flush=True)
    log_path = output_dir / (
        f"line_motion_baseline_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.csv"
    )

    plt.ion()
    fig, (ax, score_ax) = plt.subplots(1, 2, figsize=(13, 6))
    fig.tight_layout()
    score_history: list[float] = []
    z_history: list[float] = []
    lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lidar_socket.bind(("127.0.0.1", 14600))
    lidar_socket.settimeout(0.5)

    log_file = log_path.open("w", newline="", encoding="utf-8")
    phase_path = output_dir / "line_motion_phase.txt"
    log = csv.DictWriter(
        log_file,
        fieldnames=[
            "timestamp_utc",
            "phase",
            "scan",
            "north_m",
            "east_m",
            "yaw_rad",
            "speed_mps",
            "yaw_rate_rad_s",
            "raw_error",
            "orientation_error_rad",
            "offset_error_m",
            "overlap_error",
            "unmatched_fraction",
            "predicted_lines",
            "scan_lines",
            "matched_lines",
            "map_lines",
            "baseline_bucket",
            "baseline_samples",
            "baseline_z",
        ],
    )
    log.writeheader()
    log_file.flush()
    print(f"Writing scan motion/error data to {log_path}", flush=True)

    try:
        while True:
            try:
                packet, _ = lidar_socket.recvfrom(1024)
            except TimeoutError:
                print("Waiting for raw LD06 packets...")
                continue
            angles_deg, ranges_m, confidences = parse_ld06_packet(packet)
            valid = (ranges_m > 0.0) & (confidences > 0)
            packet_pose = pose_client.get_sensor_pose(Tf.identity())
            completed = False
            packet_pose_index: int | None = None
            for angle, distance in zip(angles_deg[valid], ranges_m[valid]):
                wrapped = previous_angle is not None and angle < previous_angle - 180.0
                if wrapped:
                    if seen_wrap:
                        scan_angles = np.asarray(current_angles)
                        scan_ranges = np.asarray(current_ranges)
                        scan_poses = list(current_poses)
                        scan_pose_indices = np.asarray(current_pose_indices)
                        completed = True
                    else:
                        seen_wrap = True
                    current_angles.clear()
                    current_ranges.clear()
                    current_poses.clear()
                    current_pose_indices.clear()
                    packet_pose_index = None
                if packet_pose_index is None:
                    current_poses.append(packet_pose)
                    packet_pose_index = len(current_poses) - 1
                current_angles.append(float(angle))
                current_ranges.append(float(distance))
                current_pose_indices.append(packet_pose_index)
                previous_angle = float(angle)
            if not completed:
                continue

            angles_rad, scan_ranges, tf_n_s = _deskew_scan(
                scan_angles, scan_ranges, scan_poses, scan_pose_indices
            )
            lines = extract_lidar_lines(
                angles_rad,
                scan_ranges,
                distance_threshold_m=0.1,
                max_adjacent_gap_m=3.0,
            )
            score = line_map.compare(lines, tf_n_s)
            speed_mps = float(np.linalg.norm(pose_client.velocity_ned[:2]))
            yaw_rate_rad_s = pose_client.yaw_rate_rad_s
            # Build and settle the four-wall map while stationary, then freeze
            # it so motion-related pose error cannot smear the reference map.
            if (
                not baseline.pretrained
                and 0 < displayed < baseline_scans
                and len(score.matches) >= 3
                and score.raw_error <= map_update_error_limit
            ):
                baseline.update(score.raw_error, speed_mps, yaw_rate_rad_s)
            z = (
                baseline.z_score(score.raw_error, speed_mps, yaw_rate_rad_s)
                if len(score.predicted_sensor) >= 3
                else None
            )
            score_history.append(score.raw_error)
            z_history.append(z if z is not None else np.nan)
            yaw = float(tf_n_s.rotation.as_euler("xyz")[2])
            phase = (
                phase_path.read_text(encoding="utf-8").strip()
                if phase_path.exists()
                else "unlabeled"
            )
            log.writerow(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "phase": phase,
                    "scan": displayed,
                    "north_m": float(tf_n_s.translation[0]),
                    "east_m": float(tf_n_s.translation[1]),
                    "yaw_rad": yaw,
                    "speed_mps": speed_mps,
                    "yaw_rate_rad_s": yaw_rate_rad_s,
                    "raw_error": score.raw_error,
                    "orientation_error_rad": score.orientation_error_rad,
                    "offset_error_m": score.offset_error_m,
                    "overlap_error": score.overlap_error,
                    "unmatched_fraction": score.unmatched_fraction,
                    "predicted_lines": len(score.predicted_sensor),
                    "scan_lines": len(lines),
                    "matched_lines": len(score.matches),
                    "map_lines": len(line_map.lines_navigation),
                    "baseline_bucket": baseline.bucket(speed_mps, yaw_rate_rad_s),
                    "baseline_samples": baseline.count_for(speed_mps, yaw_rate_rad_s),
                    "baseline_z": "" if z is None else z,
                }
            )
            log_file.flush()

            # Score before integrating to avoid self-matches. Freeze learning on
            # scans that already look inconsistent with the map.
            map_line_count_before = len(line_map.lines_navigation)
            if displayed == 0 or (
                displayed < map_freeze_after_scans
                and score.raw_error <= map_update_error_limit
            ):
                line_map.integrate(lines, tf_n_s)
            if len(line_map.lines_navigation) > map_line_count_before:
                yaw_deg = np.rad2deg(tf_n_s.rotation.as_euler("xyz")[2])
                print(
                    f"Map grew at scan {displayed}: "
                    f"{map_line_count_before}->{len(line_map.lines_navigation)}, "
                    f"pose=({tf_n_s.translation[0]:.2f}, {tf_n_s.translation[1]:.2f}, "
                    f"yaw={yaw_deg:.1f}deg), error={score.raw_error:.2f}, "
                    f"unmatched={score.unmatched_fraction:.2f}",
                    flush=True,
                )
                for index, mapped in enumerate(line_map.lines_navigation):
                    print(
                        f"  map[{index}] "
                        f"{mapped.start[:2].round(2).tolist()} -> "
                        f"{mapped.end[:2].round(2).tolist()}",
                        flush=True,
                    )
            displayed += 1

            if displayed % plot_every_n_scans == 0:
                ax.clear()
                if len(scan_ranges):
                    ax.scatter(
                        scan_ranges * np.sin(angles_rad),
                        scan_ranges * np.cos(angles_rad),
                        s=3,
                        color="0.65",
                        label="Current lidar points",
                    )
                _draw_lines(
                    ax,
                    score.predicted_sensor,
                    color="tab:blue",
                    label="Predicted map lines",
                )
                for index, line in enumerate(lines):
                    _draw_lines(
                        ax,
                        [line],
                        color=args.scan_line_colors[index % len(args.scan_line_colors)],
                        label="Current scan lines" if index == 0 else None,
                    )
                ax.set_aspect("equal")
                ax.set_xlim(-12, 12)
                ax.set_ylim(-12, 12)
                ax.set_xlabel("Right (m)")
                ax.set_ylabel("Forward (m)")
                if len(score.predicted_sensor) < 3:
                    z_text = "map warming"
                elif z is None:
                    z_text = "motion bin untrained"
                else:
                    z_text = f"{z:.2f}"
                ax.set_title(
                    f"Scan {displayed}: map lines {len(line_map.lines_navigation)}, "
                    f"scan lines {len(lines)}, raw error {score.raw_error:.2f}, z {z_text}\n"
                    f"orientation / 10° {score.orientation_error_rad:.2f}, "
                    f"offset / 0.15m {score.offset_error_m:.2f}, "
                    f"overlap error {score.overlap_error:.2f}, "
                    f"unmatched {score.unmatched_fraction:.2f}"
                )
                ax.grid()
                score_ax.clear()
                score_ax.plot(score_history, label="Raw discrepancy")
                score_ax.plot(z_history, label="Motion-conditioned z-score")
                score_ax.axhline(0.0, color="black", linewidth=0.7)
                score_ax.axvline(
                    baseline_scans,
                    color="gray",
                    linestyle="--",
                    label="Baseline freeze",
                )
                score_ax.set_xlabel("Completed scan")
                score_ax.set_ylabel("Score")
                score_ax.legend(loc="upper left")
                score_ax.grid()
                plt.pause(0.001)
    finally:
        lidar_socket.close()
        log_file.close()
