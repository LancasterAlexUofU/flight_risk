import socket
import time

from scipy.spatial.transform import RigidTransform as Tf

from egocentric_map import EgocentricMap
from get_pose import PoseClient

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

        packet_count += 1

        # Print about once per second, rather than hundreds of times per second.
        if packet_count % 300 == 0:
            print(
                f"Received {packet_count} packets; "
                f"latest is {len(packet)} bytes from {sender}"
            )
    # raw_lidar_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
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
