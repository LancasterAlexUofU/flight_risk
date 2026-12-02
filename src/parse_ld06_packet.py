import struct

import numpy as np


def parse_ld06_packet(packet: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(packet) != 47:
        raise ValueError(f"Expected 47 bytes; got {len(packet)}")

    if packet[0] != 0x54:
        raise ValueError(f"Bad LD06 preamble: {packet[0]:#x}")

    point_count = packet[1] & 0x1F
    if point_count != 12:
        raise ValueError(f"Expected 12 points; got {point_count}")

    angular_rate_deg_s, start_angle_cd = struct.unpack_from("<HH", packet, 2)

    distances_mm = np.empty(point_count, dtype=np.float64)
    confidences = np.empty(point_count, dtype=np.uint8)

    for i in range(point_count):
        distance_mm, confidence = struct.unpack_from("<HB", packet, 6 + 3 * i)
        distances_mm[i] = distance_mm
        confidences[i] = confidence

    end_angle_cd, timestamp_ms = struct.unpack_from("<HH", packet, 42)

    start_angle_deg = start_angle_cd / 100.0
    end_angle_deg = end_angle_cd / 100.0

    # The packet supplies only the start/end angles, so interpolate each point.
    angles_deg = interpolate_ld06_angles(
        start_angle_deg,
        end_angle_deg,
        point_count,
    )

    return angles_deg, distances_mm / 1000.0, confidences


def interpolate_ld06_angles(
    start_angle_deg: float,
    end_angle_deg: float,
    point_count: int,
) -> np.ndarray:
    if end_angle_deg < start_angle_deg:
        end_angle_deg += 360.0

    return (
        np.linspace(
            start_angle_deg,
            end_angle_deg,
            point_count,
            endpoint=True,
        )
        % 360.0
    )
