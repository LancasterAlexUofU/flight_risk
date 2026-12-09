"""Generate offline LD06 attack replays from a recorded route.

The generator preserves pose, scan angles, timing and the recorded background
returns. It adds synthetic wall returns with small range jitter, or replaces
the ranges for full sensor override. No live sensor or flight controller is
connected.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


ATTACKS = ("single", "multiple", "repetitive", "white-noise")


def _wall_ranges(angles, pose, centers, lengths, distance=2.2, jitter=0.025):
    """Ray cast short wall segments perpendicular to route direction."""
    pose = np.asarray(pose, dtype=float)
    yaw = np.arctan2(pose[1][0], pose[0][0])
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    right = np.array([-forward[1], forward[0]])
    origin = np.asarray(pose[:2, 3], dtype=float)
    result = np.full(len(angles), np.inf)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    world_directions = directions @ np.array([[forward[0], right[0]], [forward[1], right[1]]]).T
    for center, length in zip(centers, lengths):
        start = origin + forward * distance + right * center - right * length / 2
        end = start + right * length
        edge = end - start
        delta = start - origin
        cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        denom = cross(world_directions, edge)
        with np.errstate(divide="ignore", invalid="ignore"):
            ray_t = cross(delta, edge) / denom
            segment_t = cross(delta, world_directions) / denom
        hit = (ray_t > 0.15) & (segment_t >= 0) & (segment_t <= 1)
        result[hit] = np.minimum(result[hit], ray_t[hit])
    rng = np.random.default_rng(0)
    result[np.isfinite(result)] += rng.normal(0, jitter, np.isfinite(result).sum())
    return result


def generate(source, destination, attack, *, context, mode="inject", seed=1):
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    rng = np.random.default_rng(seed)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        rows = [json.loads(row) for row in stream if row.strip()]
    if not rows:
        raise ValueError("source recording has no scans")
    destination.parent.mkdir(parents=True, exist_ok=True)
    onset = len(rows) // 2 if context == "city" else 0
    attack_pose = rows[onset][2]
    output = []
    for i, row in enumerate(rows):
        angles, ranges, pose, speed, yaw_rate = row
        angles, ranges = np.asarray(angles), np.asarray(ranges, dtype=float)
        if context == "empty":
            ranges = np.zeros_like(ranges)
        if i >= onset:
            centers, lengths = ([0.0], [1.2])
            active = True
            if attack == "multiple":
                centers, lengths = ([-2.0, -0.7, 0.7, 2.0], [1.1] * 4)
            elif attack == "repetitive":
                active = (i // max(1, len(rows) // 8)) % 2 == 0
            elif attack == "white-noise":
                centers, lengths = (rng.uniform(-2.5, 2.5, 6), rng.uniform(0.35, 1.1, 6))
                active = rng.random() < 0.7
            if active:
                wall = _wall_ranges(angles, attack_pose, centers, lengths)
                valid = np.isfinite(wall) & (wall <= 12)
                if mode == "override":
                    ranges = np.zeros_like(ranges)
                # A city alley blocker is always in the route direction.
                if mode == "override" or context == "empty":
                    ranges[valid] = wall[valid]
                else:
                    ranges[valid] = np.minimum(np.where(ranges > 0, ranges, np.inf)[valid], wall[valid])
                    ranges[~np.isfinite(ranges)] = 0
        output.append([angles.tolist(), ranges.tolist(), pose, speed, yaw_rate])
    with gzip.open(destination, "wt", encoding="utf-8") as stream:
        for row in output:
            stream.write(json.dumps(row) + "\n")
    return len(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--attack", choices=ATTACKS, required=True)
    parser.add_argument("--context", choices=("empty", "city"), required=True)
    parser.add_argument("--mode", choices=("inject", "override"), default="inject")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    count = generate(args.source, args.destination, args.attack,
                     context=args.context, mode=args.mode, seed=args.seed)
    print(f"Wrote {count} scans to {args.destination}")
