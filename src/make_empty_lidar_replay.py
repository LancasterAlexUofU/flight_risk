"""Keep a recorded route's poses and timing while simulating no LiDAR returns."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def make_empty_replay(source: Path, destination: Path) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(source, "rt", encoding="utf-8") as src:
        rows = [json.loads(line) for line in src if line.strip()]
    if not rows:
        raise ValueError("source recording has no scans")
    start = np.asarray(rows[0][2], dtype=float)[:2, 3]
    first_movement = next(
        (
            i for i, row in enumerate(rows)
            if np.linalg.norm(np.asarray(row[2], dtype=float)[:2, 3] - start) >= 0.25
        ),
        0,
    )
    rows = rows[first_movement:]
    count = 0
    with gzip.open(destination, "wt", encoding="utf-8") as dst:
        for angles, ranges, pose, speed, yaw_rate in rows:
            dst.write(
                json.dumps([angles, [0.0] * len(ranges), pose, speed, yaw_rate])
                + "\n"
            )
            count += 1
    if not count:
        raise ValueError("source recording has no scans")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Wrote {make_empty_replay(args.source, args.destination)} scans")
