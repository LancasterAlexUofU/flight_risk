"""Create a local replay where a recorded lidar scan stays fixed as the pose moves.

This makes a synthetic sensor-spoofing example for the line-map replay viewer.
It only reads and writes gzip recordings; it does not connect to a live sensor.
"""

import argparse
import gzip
import json
from pathlib import Path


def make_static_replay(source: Path, destination: Path, frame_index: int = 0) -> int:
    """Copy poses from source while repeating one scan in every output frame."""
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must be different")

    destination.parent.mkdir(parents=True, exist_ok=True)
    static_scan = None
    written = 0
    with gzip.open(source, "rt", encoding="utf-8") as src:
        rows = [json.loads(line) for line in src if line.strip()]
    if not rows:
        raise ValueError(f"recording has no frames: {source}")
    if not 0 <= frame_index < len(rows):
        raise ValueError(f"frame index {frame_index} outside recording (0-{len(rows)-1})")

    scan = rows[frame_index]
    if not isinstance(scan, list) or len(scan) != 5:
        raise ValueError("expected each frame to contain [angles, ranges, pose, speed, yaw_rate]")
    static_scan = scan[:2]

    with gzip.open(destination, "wt", encoding="utf-8") as dst:
        for row in rows:
            if not isinstance(row, list) or len(row) != 5:
                raise ValueError("expected each frame to contain [angles, ranges, pose, speed, yaw_rate]")
            # Preserve each real pose and motion estimate while freezing scan data.
            dst.write(json.dumps([*static_scan, *row[2:]]) + "\n")
            written += 1
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="good-lidar .gz recording")
    parser.add_argument("destination", type=Path, help="output spoof-simulation .gz file")
    parser.add_argument(
        "--frame", type=int, default=0,
        help="recorded scan to freeze (default: first scan, initially aligned with the route)",
    )
    args = parser.parse_args()
    count = make_static_replay(args.source, args.destination, args.frame)
    print(f"Wrote {count} frozen-scan frames to {args.destination}")
