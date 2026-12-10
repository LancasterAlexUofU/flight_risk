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


def _restore_missing_bearings(angles, ranges):
    """Estimate missed rays in older deskewed full revolutions by beam index."""
    indices = np.arange(len(angles))
    nominal = indices * (2 * np.pi / len(angles))
    valid = (ranges > 0) & np.isfinite(ranges) & np.isfinite(angles)
    if not np.any(valid):
        return nominal
    # Preserve measured endpoints. Interpolate the small phase difference
    # from a uniform revolution across holes, including the 0/360 seam.
    offset = np.angle(np.exp(1j * (angles[valid] - nominal[valid])))
    repaired = nominal + np.interp(indices, indices[valid], offset, period=len(angles))
    return np.where(valid, angles, repaired)


def _synthetic_ranges(angles, attack, rng):
    """Synthesize returns directly in the current LiDAR scan frame."""
    angles = np.asarray(angles)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    result = np.full(len(angles), np.inf)
    if attack == "white-noise":
        detections = rng.random(len(angles)) < 0.85
        result[detections] = rng.uniform(0.4, 12.0, detections.sum())
        return result

    if attack == "multiple":
        # First return from a 5 m square centered on the sensor. Every beam
        # along its perimeter is retained so the line fitter sees four faces.
        result[:] = 2.5 / np.max(np.abs(directions), axis=1)
        result += rng.normal(0.0, 0.008, len(result))
        return result

    # A transverse 10 m line, 3 m in front of the sensor in its local frame.
    # The same per-beam geometry is regenerated each scan, as a sensor spoof.
    forward_m = 3.0
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = forward_m / directions[:, 0]
        lateral = distance * directions[:, 1]
    hit = (distance > 0) & (np.abs(lateral) <= 5.0)
    result[hit] = distance[hit] + rng.normal(0.0, 0.015, hit.sum())
    return result


def generate(source, destination, attack, *, context, mode="inject", seed=1,
             trigger_east_m=0.0, scan_rate_hz=None, trim_stationary=True):
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    rng = np.random.default_rng(seed)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        rows = [json.loads(row) for row in stream if row.strip()]
    if not rows:
        raise ValueError("source recording has no scans")
    destination.parent.mkdir(parents=True, exist_ok=True)
    route_metadata = source.parent / "route.json"
    origin_east = 0.0
    if route_metadata.exists():
        metadata = json.loads(route_metadata.read_text(encoding="utf-8"))
        origin_east = metadata.get("ekf_origin_city_ne_m", [0.0, 0.0])[1]
        phases = source.parent / "phases.txt"
        if scan_rate_hz is None and phases.exists() and metadata.get("route_seconds"):
            labels = phases.read_text().splitlines()
            if len(labels) == len(rows):
                timed = sum(label in metadata["phase_seconds"] for label in labels)
                if timed:
                    scan_rate_hz = timed / metadata["route_seconds"]
    if scan_rate_hz is None:
        scan_rate_hz = 2152 / 360  # Nominal LD06 revolutions per second in SITL.
    if scan_rate_hz <= 0:
        raise ValueError("scan rate must be positive")
    if trim_stationary:
        start = np.asarray(rows[0][2], dtype=float)[:2, 3]
        first_movement = next(
            (
                i for i, row in enumerate(rows)
                if np.linalg.norm(np.asarray(row[2], dtype=float)[:2, 3] - start) >= 0.25
            ),
            0,
        )
        rows = rows[first_movement:]
    if not rows:
        raise ValueError("route contains no moving scans")
    onset = next(
        (
            i for i, row in enumerate(rows)
            if row[2][1][3] + origin_east >= trigger_east_m
        ),
        len(rows),
    )
    if onset == len(rows):
        raise ValueError(f"route never crosses east={trigger_east_m:g} m")
    output = []
    for i, row in enumerate(rows):
        angles, ranges, pose, speed, yaw_rate = row
        angles, ranges = np.asarray(angles), np.asarray(ranges, dtype=float)
        if i >= onset:
            bearings = _restore_missing_bearings(angles, ranges)
        if context == "empty":
            ranges = np.zeros_like(ranges)
        if i >= onset:
            active = True
            if attack == "repetitive":
                active = int((i - onset) / (3 * scan_rate_hz)) % 2 == 0
            if active:
                angles = bearings
                wall = _synthetic_ranges(angles, attack, rng)
                valid = np.isfinite(wall) & (wall <= 12)
                if mode == "override":
                    ranges = np.zeros_like(ranges)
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
    parser.add_argument(
        "--trigger-east", type=float, default=0.0,
        help="city east coordinate for attack onset (default: surveyed center, 0 m)",
    )
    args = parser.parse_args()
    count = generate(args.source, args.destination, args.attack,
                     context=args.context, mode=args.mode, seed=args.seed,
                     trigger_east_m=args.trigger_east)
    print(f"Wrote {count} scans to {args.destination}")
