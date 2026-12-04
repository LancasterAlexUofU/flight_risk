"""Live LD06 demo: compare each scan with the pose-predicted global line map."""

import socket
import time

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import RigidTransform as Tf

from extract_lidar_lines import extract_lidar_lines
from get_pose import PoseClient
from line_map import HealthyScoreBaseline, LineMap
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


def _deskew_scan(
    angles_deg: np.ndarray,
    ranges_m: np.ndarray,
    poses_n_s: list[Tf],
    pose_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Tf]:
    """Move each packet's points into the sensor frame at scan midpoint."""
    angles_rad = np.deg2rad(angles_deg)
    points_sensor = np.column_stack(
        [ranges_m * np.cos(angles_rad), ranges_m * np.sin(angles_rad), np.zeros_like(ranges_m)]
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
    pose_client = PoseClient()
    line_map = LineMap()
    baseline = HealthyScoreBaseline()
    current_angles: list[float] = []
    current_ranges: list[float] = []
    current_poses: list[Tf] = []
    current_pose_indices: list[int] = []
    previous_angle = None
    seen_wrap = False
    displayed = 0
    baseline_scans = 30
    map_update_error_limit = 1.0
    plot_every_n_scans = 3

    plt.ion()
    fig, (ax, score_ax) = plt.subplots(1, 2, figsize=(13, 6))
    fig.tight_layout()
    score_history: list[float] = []
    z_history: list[float] = []
    lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lidar_socket.bind(("127.0.0.1", 14600))
    lidar_socket.settimeout(0.5)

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
            if displayed < baseline_scans:
                baseline.update(score.raw_error)
            z = baseline.z_score(score.raw_error) if baseline.count else 0.0
            score_history.append(score.raw_error)
            z_history.append(z)

            # Score before integrating to avoid self-matches. Freeze learning on
            # scans that already look inconsistent with the map.
            map_line_count_before = len(line_map.lines_navigation)
            if displayed == 0 or score.raw_error <= map_update_error_limit:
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
                _draw_lines(ax, lines, color="tab:orange", label="Current scan lines")
                ax.set_aspect("equal")
                ax.set_xlim(-12, 12)
                ax.set_ylim(-12, 12)
                ax.set_xlabel("Right (m)")
                ax.set_ylabel("Forward (m)")
                ax.set_title(
                    f"Scan {displayed}: map lines {len(line_map.lines_navigation)}, "
                    f"scan lines {len(lines)}, raw error {score.raw_error:.2f}, z {z:.2f}\n"
                    f"orientation / 10° {score.orientation_error_rad:.2f}, "
                    f"offset / 0.15m {score.offset_error_m:.2f}, "
                    f"overlap error {score.overlap_error:.2f}, "
                    f"unmatched {score.unmatched_fraction:.2f}"
                )
                ax.grid()
                score_ax.clear()
                score_ax.plot(score_history, label="Raw discrepancy")
                score_ax.plot(z_history, label="Healthy baseline z-score")
                score_ax.axhline(0.0, color="black", linewidth=0.7)
                score_ax.axvline(
                    baseline_scans, color="gray", linestyle="--", label="Baseline freeze"
                )
                score_ax.set_xlabel("Completed scan")
                score_ax.set_ylabel("Score")
                score_ax.legend(loc="upper left")
                score_ax.grid()
                plt.pause(0.001)
    finally:
        lidar_socket.close()
