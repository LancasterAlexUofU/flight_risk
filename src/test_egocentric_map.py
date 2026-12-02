import socket
import time
from collections import deque

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import RigidTransform as Tf

from egocentric_map import EgocentricMap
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

    angles_history = deque(maxlen=800)
    ranges_history = deque(maxlen=800)

    plt.ion()

    fig, ax = plt.subplots()
    packet_count = 0

    raw_lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    raw_lidar_socket.bind(("127.0.0.1", 14600))
    raw_lidar_socket.settimeout(0.5)

    start_time = time.monotonic()
    packet_count = 0

    while time.monotonic() - start_time < 30.0:
        try:
            packet, sender = raw_lidar_socket.recvfrom(1024)
        except TimeoutError:
            print("Waiting for raw LD06 packets...")
            continue

        angles_deg, ranges_m, confidences = parse_ld06_packet(packet)
        valid = (ranges_m > 0.0) & (confidences > 0)

        angles_history.extend(angles_deg[valid])
        ranges_history.extend(ranges_m[valid])

        packet_count += 1

        # Redraw only every few packets.
        if packet_count % 5 != 0:
            continue

        angles_rad = np.deg2rad(np.asarray(angles_history))
        ranges_m = np.asarray(ranges_history)

        # Body FRD: x forward, y right.
        forward_m = ranges_m * np.cos(angles_rad)
        right_m = ranges_m * np.sin(angles_rad)

        ax.clear()
        ax.scatter(right_m, forward_m, s=4)

        ax.set_aspect("equal")
        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)
        ax.set_xlabel("Right (m)")
        ax.set_ylabel("Forward (m)")
        ax.set_title("Rolling raw LD06 scan")
        ax.grid()

        plt.pause(0.001)

        # angles_deg, distances_m, confidences = parse_ld06_packet(packet)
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
