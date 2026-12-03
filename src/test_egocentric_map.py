import socket
import time
from collections import deque

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import RigidTransform as Tf

from egocentric_map import EgocentricMap
from extract_lidar_lines import extract_lidar_lines
from get_pose import PoseClient
from parse_ld06_packet import parse_ld06_packet

if __name__ == "__main__":
    # pose_client = PoseClient()
    #
    # egocentric_map = EgocentricMap(
    #     pose_client=pose_client,
    #     max_sensor_range=12,
    #     resolution=0.01,
    #     acceptable_plane_tilt=5,
    #     tf_b_s=Tf.identity(),
    # )

    current_angles_deg: list[float] = []
    current_ranges_m: list[float] = []

    display_angles_deg: np.ndarray | None = None
    display_ranges_m: np.ndarray | None = None

    previous_angle_deg: float | None = None
    seen_first_wrap = False

    plt.ion()

    fig, ax = plt.subplots()

    raw_lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    raw_lidar_socket.bind(("127.0.0.1", 14600))
    raw_lidar_socket.settimeout(0.5)

    start_time = time.monotonic()

    while time.monotonic() - start_time < 3000.0:
        try:
            packet, sender = raw_lidar_socket.recvfrom(1024)
        except TimeoutError:
            print("Waiting for raw LD06 packets...")
            continue

        angles_deg, ranges_m, confidences = parse_ld06_packet(packet)
        valid = (ranges_m > 0.0) & (confidences > 0)

        completed_scan = False

        # Add each valid measurement to the scan currently being assembled.
        for angle_deg, range_m in zip(angles_deg[valid], ranges_m[valid]):
            # LD06 angles normally increase. A large backwards jump means
            # it wrapped from near 360 degrees back to near 0 degrees.
            wrapped = (
                previous_angle_deg is not None
                and angle_deg < previous_angle_deg - 180.0
            )

            if wrapped:
                if seen_first_wrap:
                    # This is a complete revolution. Freeze it for display.
                    display_angles_deg = np.asarray(current_angles_deg)
                    display_ranges_m = np.asarray(current_ranges_m)
                    completed_scan = True
                else:
                    # The program began halfway through a revolution.
                    # Discard that partial first scan.
                    seen_first_wrap = True

                current_angles_deg.clear()
                current_ranges_m.clear()

            current_angles_deg.append(angle_deg)
            current_ranges_m.append(range_m)
            previous_angle_deg = angle_deg

        # Do not show a partial scan. Redraw only after a full revolution.
        if not completed_scan or display_angles_deg is None or display_ranges_m is None:
            continue

        angles_rad = np.deg2rad(display_angles_deg)

        # Body FRD: x forward, y right.
        forward_m = display_ranges_m * np.cos(angles_rad)
        right_m = display_ranges_m * np.sin(angles_rad)

        ax.clear()
        ax.scatter(right_m, forward_m, s=4)

        lines = extract_lidar_lines(
            angles_rad=angles_rad,
            ranges_m=display_ranges_m,
            distance_threshold_m=0.1,
            max_adjacent_gap_m=3.0,
        )

        for line in lines:
            start_forward_m, start_right_m = line.start
            end_forward_m, end_right_m = line.end

            ax.plot(
                [start_right_m, end_right_m],
                [start_forward_m, end_forward_m],
                color="red",
                linewidth=2,
                zorder=3,
            )

        ax.set_aspect("equal")
        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)
        ax.set_xlabel("Right (m)")
        ax.set_ylabel("Forward (m)")
        ax.set_title("Current complete raw LD06 scan")
        ax.grid()

        plt.pause(
            0.001
        )  # angles_deg, distances_m, confidences = parse_ld06_packet(packet)
        #
        # print("angles:", angles_deg)
        # print("ranges:", distances_m)
        # print("confidence:", confidences)

    #     packet_count += 1
    #
    #     # Print about once per second, rather than hundreds of times per second.
    #     if packet_count % 300 == 0:
    #         print(
    #             f"Received {packet_count} packets; "
    #             f"latest is {len(packet)} bytes from {sender}"
    #         )
    # # raw_lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # raw_lidar_socket.bind(("127.0.0.1", 14600))
    #
    # start_time = time.monotonic()
    # while time.monotonic() - start_time < 30.0:
    #     tf_n_b = pose_client.get_body_pose()
    #
    #     packet, sender = raw_lidar_socket.recvfrom(1024)
    #     print(f"Got {len(packet)} raw LD06 bytes from {sender}")
    #
    #     # print(
    #     #     "translation NED:",
    #     #     tf_n_b.translation,
    #     #     "rotation xyzw:",
    #     #     tf_n_b.rotation.as_quat(),
    #     # )
    #
    #     time.sleep(0.1)  # print at 10 Hz
