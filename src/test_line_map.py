"""Live LD06 demo: compare each scan with the pose-predicted global line
map."""

import argparse
import csv
import gzip
import json
import socket
from collections import deque
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import to_rgba
from scipy.spatial.transform import RigidTransform as Tf
from scipy.spatial.transform import Rotation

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


def _draw_drone(ax, x, y, *, yaw, sensor_view=False):
    """Draw four rotors and a short arrow along the drone's forward axis."""
    forward = np.array([0.0, 1.0]) if sensor_view else np.array([np.sin(yaw), np.cos(yaw)])
    right = np.array([1.0, 0.0]) if sensor_view else np.array([np.cos(yaw), -np.sin(yaw)])
    center = np.array([x, y])
    rotors = [
        center + forward * fore + right * side
        for fore in (-0.2, 0.2)
        for side in (-0.2, 0.2)
    ]
    points = np.asarray(rotors)
    ax.scatter(points[:, 0], points[:, 1], s=24, facecolors="none",
               edgecolors="black", linewidths=1.2, zorder=10)
    ax.plot([x, x + forward[0] * 0.65], [y, y + forward[1] * 0.65],
            color="black", linewidth=1.5, zorder=10)


def _load_ground_truth(path):
    if path is None or not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    walls = np.asarray(metadata.get("city_walls_m", []), dtype=float).reshape(-1, 2, 2)
    origin_north, origin_east = metadata.get("ekf_origin_city_ne_m", (0.0, 0.0))
    walls[:, :, 0] -= origin_north
    walls[:, :, 1] -= origin_east
    return walls


class _NullLogFile:
    def write(self, _value):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def _scan_colors(value: str) -> list[str]:
    colors = [color.strip() for color in value.split(",")]
    if not colors or any(not color for color in colors):
        raise argparse.ArgumentTypeError("provide comma-separated Matplotlib colors")
    for color in colors:
        try:
            rgba = to_rgba(color)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid scan line color: {color}"
            ) from exc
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
    corrected_ranges[ranges_m <= 0] = 0.0
    corrected_angles = np.arctan2(points_mid_sensor[:, 1], points_mid_sensor[:, 0])
    return corrected_angles, corrected_ranges, midpoint_pose


def _read_scans(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in stream:
            angles, ranges, pose, speed, yaw_rate = json.loads(row)
            yield (
                np.asarray(angles),
                np.asarray(ranges),
                Tf.from_matrix(pose),
                speed,
                yaw_rate,
            )


def _live_scans(scan_plane):
    pose_client = PoseClient()
    current_angles: list[float] = []
    current_ranges: list[float] = []
    current_poses: list[Tf] = []
    current_pose_indices: list[int] = []
    previous_angle = None
    seen_wrap = False
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as lidar_socket:
        lidar_socket.bind(("127.0.0.1", 14600))
        lidar_socket.settimeout(0.5)
        while True:
            try:
                packet, _ = lidar_socket.recvfrom(1024)
            except TimeoutError:
                print("Waiting for raw LD06 packets...")
                continue
            angles, ranges, confidences = parse_ld06_packet(packet)
            packet_pose = pose_client.get_sensor_pose(Tf.identity())
            if scan_plane == "horizontal":
                # The custom SITL ray caster adds yaw to bearing, even when
                # the aircraft pitches into a turn or accelerates.
                forward = packet_pose.rotation.as_matrix()[:, 0]
                heading = np.arctan2(forward[1], forward[0])
                packet_pose = Tf.from_components(
                    packet_pose.translation, Rotation.from_euler("z", heading)
                )
            packet_pose_index = None
            for angle, distance in zip(angles, np.where(confidences > 0, ranges, 0.0)):
                if previous_angle is not None and angle < previous_angle - 180.0:
                    if seen_wrap:
                        corrected = _deskew_scan(
                            np.asarray(current_angles),
                            np.asarray(current_ranges),
                            current_poses,
                            np.asarray(current_pose_indices),
                        )
                        yield (
                            *corrected,
                            float(np.linalg.norm(pose_client.velocity_ned[:2])),
                            pose_client.yaw_rate_rad_s,
                        )
                    seen_wrap = True
                    current_angles.clear()
                    current_ranges.clear()
                    current_poses.clear()
                    current_pose_indices.clear()
                    packet_pose_index = None
                if packet_pose_index is None:
                    packet_pose_index = len(current_poses)
                    current_poses.append(packet_pose)
                current_angles.append(float(angle))
                current_ranges.append(float(distance))
                current_pose_indices.append(packet_pose_index)
                previous_angle = float(angle)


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
    parser.add_argument(
        "--headless", action="store_true", help="log scans without opening a window"
    )
    parser.add_argument("--scans", type=int, help="exit after this many complete scans")
    parser.add_argument(
        "--score-graph", action=argparse.BooleanOptionalAction, default=None,
        help="show the score history graph (default: off for replay, on for live scans)",
    )
    parser.add_argument(
        "--scan-title", action="store_true",
        help="show scan number, wall count, and disagreement above the drone view",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    parser.add_argument(
        "--csv", type=Path, metavar="FILE.csv",
        help="write per-scan diagnostics to this CSV file",
    )
    parser.add_argument(
        "--baseline", type=Path, help="optional baseline trained with this mapper"
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="route.json containing surveyed walls; defaults to route.json beside replay",
    )
    parser.add_argument(
        "--scan-plane",
        choices=("horizontal", "body"),
        default="horizontal",
        help="live rays follow yaw only (custom SITL) or the full sensor attitude",
    )
    parser.add_argument(
        "--video",
        type=Path,
        metavar="FILE.mp4",
        help="save the visualization as an MP4 video",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="frames per second for --video (default: 10)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--record", type=Path, help="save deskewed scans and poses to a new gzip file"
    )
    source.add_argument(
        "--replay", type=Path, help="read a recorded flight without sockets or delays"
    )
    args = parser.parse_args()

    if args.scans is not None and args.scans < 1:
        parser.error("--scans must be positive")
    if args.video_fps < 1:
        parser.error("--video-fps must be positive")

    # A video still needs a figure, but --headless prevents a GUI window.
    show_plot = not args.headless
    render_plot = show_plot or args.video is not None
    show_score_graph = args.score_graph if args.score_graph is not None else not args.replay

    matplotlib.use("Agg" if not show_plot else "TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.lines import Line2D

    if args.video and not FFMpegWriter.isAvailable():
        parser.error(
            "FFmpeg is required for --video. Install it with: sudo apt install ffmpeg"
        )

    line_map = LineMap()
    baseline = MotionConditionedBaseline()
    displayed = 0
    baseline_scans = 30
    map_update_error_limit = 0.5
    plot_every_n_scans = 3
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.baseline:
        baseline = MotionConditionedBaseline.load(args.baseline)
        print(f"Loaded motion baseline from {args.baseline}", flush=True)

    log_path = args.csv

    ground_truth_path = args.ground_truth
    if ground_truth_path is None and args.replay:
        candidate = args.replay.parent / "route.json"
        if candidate.exists():
            ground_truth_path = candidate
    ground_truth_walls = _load_ground_truth(ground_truth_path)

    if render_plot:
        if show_plot:
            plt.ion()
        if show_score_graph:
            fig, (ax, score_ax, truth_ax) = plt.subplots(1, 3, figsize=(18, 6))
        else:
            fig, (ax, truth_ax) = plt.subplots(1, 2, figsize=(12, 6))
            score_ax = None
        fig.tight_layout()

    score_history = deque(maxlen=300)
    disagreement_history = deque(maxlen=300)
    navigation_path = deque(maxlen=1200)
    log_file = (
        log_path.open("w", newline="", encoding="utf-8")
        if log_path
        else _NullLogFile()
    )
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
            "unexplained_scan_fraction",
            "merged_wall_ids",
            "pending_segments",
            "map_lines",
            "verified_walls",
            "learning_paused",
            "wall_motion_confidence",
            "wall_offset_rms_m",
            "disagreement",
            "sustained_disagreement",
            "baseline_bucket",
            "baseline_samples",
            "baseline_z",
            "scan_line_evidence",
        ],
    )
    log.writeheader()
    log_file.flush()
    if log_path:
        print(f"Writing scan motion/error data to {log_path}", flush=True)

    try:
        source = (
            _read_scans(args.replay) if args.replay else _live_scans(args.scan_plane)
        )

        with ExitStack() as stack:
            stack.enter_context(closing(source))

            recording = (
                stack.enter_context(gzip.open(args.record, "xt", encoding="utf-8"))
                if args.record
                else None
            )

            video_writer = None
            if args.video:
                args.video.parent.mkdir(parents=True, exist_ok=True)
                video_writer = FFMpegWriter(
                    fps=args.video_fps,
                    metadata={"title": "Line-map replay"},
                )
                stack.enter_context(video_writer.saving(fig, str(args.video), dpi=120))
                print(f"Writing video to {args.video}", flush=True)

            for angles_rad, scan_ranges, tf_n_s, speed_mps, yaw_rate_rad_s in islice(
                source, args.scans
            ):
                if recording:
                    json.dump(
                        [
                            angles_rad.tolist(),
                            scan_ranges.tolist(),
                            tf_n_s.as_matrix().tolist(),
                            speed_mps,
                            yaw_rate_rad_s,
                        ],
                        recording,
                    )
                    recording.write("\n")

                lines = extract_lidar_lines(
                    angles_rad,
                    scan_ranges,
                    distance_threshold_m=0.1,
                    max_adjacent_gap_m=0.35,
                )
                score = line_map.integrate(
                    lines, tf_n_s, angles_rad=angles_rad, ranges_m=scan_ranges
                )

                # Retain the historical geometric-error diagnostic for CSV consumers.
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
                disagreement_history.append(score.sustained_disagreement)
                yaw = float(tf_n_s.rotation.as_euler("xyz")[2])
                navigation_path.append(
                    (float(tf_n_s.translation[1]), float(tf_n_s.translation[0]), yaw)
                )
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
                        "scan_line_evidence": json.dumps([
                            {
                                "scan_index": i,
                                "support": round(e.support, 4),
                                "conflict": round(e.conflict, 4),
                                "supporting_views": e.supporting_views,
                                "conflicting_views": e.conflicting_views,
                            }
                            for i, e in enumerate(score.scan_line_evidence)
                        ]),
                        "matched_lines": len(score.matches) + len(score.fragments),
                        "unexplained_scan_fraction": score.unexplained_fraction,
                        "merged_wall_ids": " ".join(map(str, score.merged_wall_ids)),
                        "pending_segments": len(line_map.pending),
                        "learning_paused": score.learning_paused,
                        "wall_motion_confidence": " ".join(
                            f"{t.id}={t.motion_confidence:.3f}" for t in line_map.tracks
                        ),
                        "wall_offset_rms_m": " ".join(
                            f"{t.id}={np.sqrt(t.mean_squared_offset_m2):.3f}"
                            for t in line_map.tracks
                            if t.observations > 1
                        ),
                        "verified_walls": sum(
                            t.verified_views >= 2 for t in line_map.tracks
                        ),
                        "disagreement": score.disagreement,
                        "sustained_disagreement": score.sustained_disagreement,
                        "map_lines": len(line_map.lines_navigation),
                        "baseline_bucket": baseline.bucket(speed_mps, yaw_rate_rad_s),
                        "baseline_samples": baseline.count_for(
                            speed_mps, yaw_rate_rad_s
                        ),
                        "baseline_z": "" if z is None else z,
                    }
                )
                log_file.flush()

                displayed += 1

                if render_plot and displayed % plot_every_n_scans == 0:
                    ax.clear()

                    if np.any(scan_ranges > 0):
                        ax.scatter(
                            scan_ranges[scan_ranges > 0]
                            * np.sin(angles_rad[scan_ranges > 0]),
                            scan_ranges[scan_ranges > 0]
                            * np.cos(angles_rad[scan_ranges > 0]),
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
                        evidence = score.scan_line_evidence[index]
                        color = args.scan_line_colors[index % len(args.scan_line_colors)]
                        _draw_lines(
                            ax,
                            [line],
                            color=color,
                            label="Current scan lines" if index == 0 else None,
                        )
                        label = (
                            f"{evidence.support:.0%} support / {evidence.conflict:.0%} conflict"
                            if evidence.supporting_views or evidence.conflicting_views
                            else "unknown"
                        )
                        center = (line.start + line.end) / 2
                        ax.annotate(
                            f"S{index} {label}", (center[1], center[0]),
                            xytext=(0, -12), textcoords="offset points",
                            color=color, fontsize=8,
                        )

                    ax.set_aspect("equal")
                    ax.set_xlim(-12, 12)
                    ax.set_ylim(-12, 12)
                    ax.set_xlabel("Right (m)")
                    ax.set_ylabel("Forward (m)")
                    _draw_drone(ax, 0.0, 0.0, yaw=0.0, sensor_view=True)

                    tracks_by_id = {track.id: track for track in line_map.tracks}
                    for wall_id, predicted in zip(
                        score.predicted_ids, score.predicted_sensor
                    ):
                        if wall_id in tracks_by_id:
                            center = (predicted.start + predicted.end) / 2
                            confidence = tracks_by_id[wall_id].motion_confidence
                            ax.text(
                                center[1], center[0], f"#{wall_id} {confidence:.0%}"
                            )

                    title = "Lidar View"
                    if args.scan_title:
                        title += (
                            f"\nScan {displayed} · {len(line_map.tracks)} mapped walls"
                            f" · disagreement {score.sustained_disagreement:.2f}"
                        )
                    ax.set_title(title)
                    ax.legend(handles=[
                        Line2D([], [], color="0.65", marker=".", linestyle="None",
                               label="Lidar points"),
                        Line2D([], [], color=args.scan_line_colors[0], linewidth=2,
                               label="Lidar lines (various colors)"),
                        Line2D([], [], color="tab:blue", linewidth=2,
                               label="Predicted map walls"),
                    ], loc="upper left", fontsize="small")
                    ax.grid()

                    if score_ax is not None:
                        score_ax.clear()
                        scan_numbers = range(
                            displayed - len(score_history) + 1, displayed + 1
                        )
                        score_ax.plot(
                            scan_numbers, score_history, label="Geometric discrepancy"
                        )
                        score_ax.plot(
                            scan_numbers,
                            disagreement_history,
                            label="Sustained disagreement",
                        )
                        score_ax.set_xlabel("Completed scan")
                        score_ax.set_ylabel("Score")
                        score_ax.legend(loc="upper left")
                        score_ax.grid()

                    truth_ax.clear()
                    if ground_truth_walls is not None:
                        for index, wall in enumerate(ground_truth_walls):
                            truth_ax.plot(
                                wall[:, 1], wall[:, 0], color="0.35", linewidth=2,
                                label="Surveyed city walls" if index == 0 else None,
                            )
                    if navigation_path:
                        path_points = np.asarray(navigation_path)
                        truth_ax.plot(path_points[:, 0], path_points[:, 1],
                                      color="tab:blue", linewidth=1, label="Flight path")
                        drone_east, drone_north, drone_yaw = path_points[-1]
                        _draw_drone(truth_ax, drone_east, drone_north, yaw=drone_yaw)
                    truth_ax.set_aspect("equal")
                    truth_ax.set_xlabel("East (m)")
                    truth_ax.set_ylabel("North (m)")
                    truth_ax.set_title("Ground truth · surveyed geometry")
                    truth_ax.grid()
                    if ground_truth_walls is not None or navigation_path:
                        truth_ax.legend(loc="upper left")

                    fig.canvas.draw()

                    if video_writer:
                        video_writer.grab_frame()

                    if show_plot:
                        plt.pause(0.001)
    finally:
        log_file.close()
