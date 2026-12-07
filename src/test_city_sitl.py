"""Score a recorded city-1 SITL flight against the simulator's finite walls.

Run as a script with the run directory. A failed acceptance check exits 1 and
preserves the per-scan evidence, worst-frame plot, and summary.
"""

import argparse
import csv
import json
import re
import unittest
from collections import defaultdict
from itertools import pairwise, zip_longest
from pathlib import Path

import numpy as np

from extract_lidar_lines import extract_lidar_lines
from line_map import LineMap
from test_line_map import _read_scans


def city_walls(header):
    block = header.read_text().split("Wall city1_walls[] = {")[1].split("};")[0]
    rows = [
        re.findall(r"(-?[\d.]+)f", row)
        for row in block.splitlines()
        if row.strip().startswith("{")
    ]
    return np.asarray(rows, dtype=float).reshape(-1, 2, 2) / 100


def identify(points, walls):
    """Assign only if angle and both endpoints agree with a finite city face."""
    edges = walls[:, 1] - walls[:, 0]
    lengths = np.linalg.norm(edges, axis=1)
    axes = edges / lengths[:, None]
    delta = points[1] - points[0]
    length = np.linalg.norm(delta)
    if length < 1e-6:
        return None
    rel = points[None, :, :] - walls[:, :1, :]
    along = np.einsum("wij,wj->wi", rel, axes)
    ends = np.clip(along, 0, lengths[:, None])
    error = np.linalg.norm(rel - ends[:, :, None] * axes[:, None, :], axis=2).max(
        axis=1
    )
    error[np.abs(axes @ delta / length) < np.cos(np.deg2rad(15))] = np.inf
    wall = int(np.argmin(error))
    if error[wall] > 1.0:
        return None
    return wall, sorted(ends[wall]), float(error[wall])


def duplicate_ids(assignments):
    """Count additional IDs with overlapping coverage; disjoint pieces are valid."""
    groups = defaultdict(list)
    for track, assignment in assignments.items():
        if assignment is not None:
            wall, interval, _ = assignment
            groups[wall].append((track, *interval))
    duplicates = set()
    for pieces in groups.values():
        kept = []
        for track, lo, hi in sorted(pieces, key=lambda p: (p[1] - p[2], p[0])):
            if any(
                min(end, hi) - max(start, lo)
                >= max(0.25, 0.5 * min(hi - lo, end - start))
                for start, end in kept
            ):
                duplicates.add(track)
            else:
                kept.append((lo, hi))
    return duplicates


def visible_faces(position, walls):
    """First-hit bearings in a 12 m 360° scan. Ignore tiny corner glimpses."""
    a = np.deg2rad(np.arange(0, 360, 0.5))
    beams = np.stack((np.cos(a), np.sin(a)), axis=1)

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    start = walls[:, 0] - position
    edges = walls[:, 1] - walls[:, 0]
    denom = cross(beams[:, None], edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = cross(start, edges) / denom
        frac = cross(start, beams[:, None]) / denom
    hits = (distance > 0) & (distance <= 12) & (frac >= 0) & (frac <= 1)
    distance[~hits] = np.inf
    nearest = np.argmin(distance, axis=1)[hits.any(axis=1)]
    return set(np.flatnonzero(np.bincount(nearest, minlength=len(walls)) >= 12))


def evaluate(folder):
    meta = json.loads((folder / "route.json").read_text())
    walls = np.asarray(meta["city_walls_m"])
    origin = np.asarray(meta["ekf_origin_city_ne_m"])
    mapper = LineMap()
    rows = []
    worst_key = (-1, -1)
    phases = (folder / "phases.txt").read_text().splitlines()
    for i, (frame, phase) in enumerate(
        zip_longest(_read_scans(folder / "scans.jsonl.gz"), phases)
    ):
        if frame is None or phase is None:
            raise ValueError("phase and recording lengths differ")
        angles, ranges, pose, speed, rate = frame
        lines = extract_lidar_lines(
            angles, ranges, distance_threshold_m=0.1, max_adjacent_gap_m=0.35
        )
        score = mapper.integrate(lines, pose, angles_rad=angles, ranges_m=ranges)
        if phase == "startup":
            continue
        points = {
            t.id: np.stack((t.line.start[:2], t.line.end[:2])) + origin
            for t in mapper.tracks
        }
        assigned = {key: identify(p, walls) for key, p in points.items()}
        extras = duplicate_ids(assigned)
        unknown = {key for key, value in assigned.items() if value is None}
        position = origin + pose.translation[:2]
        visible = visible_faces(position, walls)
        represented = {a[0] for a in assigned.values() if a}
        row = {
            "scan": i,
            "phase": phase,
            "north": position[0],
            "east": position[1],
            "speed": speed,
            "heading_deg": np.rad2deg(
                np.arctan2(
                    pose.rotation.as_matrix()[1, 0], pose.rotation.as_matrix()[0, 0]
                )
            ),
            "yaw_deg_s": abs(np.rad2deg(rate)),
            "rays": len(angles),
            "tracks": len(points),
            "survey_faces_represented": len(represented),
            "duplicates": len(extras),
            "duplicate_ids": " ".join(str(i) for i in sorted(extras)),
            "unassigned_ids": " ".join(str(i) for i in sorted(unknown)),
            "wall_assignments": " ".join(
                f"{key}:{value[0]}"
                for key, value in assigned.items()
                if value is not None
            ),
            "geometric_discrepancy": score.raw_error,
            "unassigned": len(unknown),
            "visible": len(visible),
            "missing": len(visible - represented),
            "disagreement": score.sustained_disagreement,
            "paused": score.learning_paused,
        }
        rows.append(row)
        key = (len(extras), len(unknown))
        if key > worst_key:
            worst_key = key
            worst = row, points, extras, unknown, position
    if not rows:
        raise ValueError("no route scans")
    with (folder / "evaluation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    last = [r for r in rows if r["phase"] == "settle"][-40:]
    motion = [r for r in rows if r["speed"] > 0.5 or r["yaw_deg_s"] > 5]
    if not motion or len(last) < 40:
        raise ValueError("missing motion or final hover")
    complete_fraction = sum(740 <= r["rays"] <= 765 for r in rows) / len(rows)
    if complete_fraction < 0.95:
        raise ValueError(
            f"unreliable LD06 capture: only {complete_fraction:.1%} near 753 rays/revolution"
        )
    bad = sum(bool(r["duplicates"]) for r in rows)
    result = {
        "scenario": meta["scenario"],
        "scans": len(rows),
        "complete_fraction": complete_fraction,
        "simulated_seconds": meta["route_seconds"],
        "distance_m": sum(
            np.hypot(b["north"] - a["north"], b["east"] - a["east"])
            for a, b in pairwise(rows)
        ),
        "peak_tracks": max(r["tracks"] for r in rows),
        "worst_scan": worst[0]["scan"],
        "peak_duplicates": worst_key[0],
        "duplicate_scans": bad,
        "peak_unassigned": max(r["unassigned"] for r in rows),
        "final": rows[-1],
        "speed_p90": float(np.percentile([r["speed"] for r in motion], 90)),
        "speed_max": max(r["speed"] for r in motion),
        "yaw_p90": float(np.percentile([r["yaw_deg_s"] for r in motion], 90)),
        "yaw_max": max(r["yaw_deg_s"] for r in motion),
        "fast_turn_scans": sum(
            r["speed"] >= 3 and r["yaw_deg_s"] >= 45 for r in motion
        ),
        "paused_scans": sum(r["paused"] for r in rows),
    }
    checks = {
        "flight_coverage": result["simulated_seconds"] >= 140
        and result["distance_m"] >= 150
        and result["fast_turn_scans"] >= 30
        and result["yaw_p90"] >= 55
        and result["speed_max"] >= 5,
        "duplicate_frames_at_most_5pct": bad <= 0.05 * len(rows),
        "settled_map_has_no_duplicates_or_unassigned": all(
            r["duplicates"] == r["unassigned"] == 0 for r in last
        ),
        "settled_map_covers_visible_faces": all(
            r["missing"] == 0 and r["visible"] >= 4 for r in last
        ),
        "healthy_learning_paused_at_most_1pct": result["paused_scans"]
        <= 0.01 * len(rows),
    }
    if meta["scenario"] == "maneuvers":

        def phase_rows(name):
            return [r for r in rows if r["phase"] == name]

        checks["flight_coverage"] = (
            result["distance_m"] >= 60 and result["simulated_seconds"] >= 100
        )
        turns = phase_rows("slow-turn")
        checks["slow_turn"] = sum(10 <= r["yaw_deg_s"] <= 22 for r in turns) >= 120
        for cycle in (1, 2):
            approach = phase_rows(f"approach-{cycle}")
            retreat = phase_rows(f"back-away-{cycle}")
            checks[f"wall_pass_{cycle}"] = bool(
                approach
                and retreat
                and approach[-1]["north"] - approach[0]["north"] > 2.4
                and retreat[0]["north"] - retreat[-1]["north"] > 2.4
                and all(abs(r["heading_deg"]) < 10 for r in approach + retreat)
            )
        for leg, target in {
            "east": (1, 11),
            "north": (12, 11),
            "west": (12, 0),
            "south": (1, 0),
        }.items():
            leg_rows = phase_rows(f"lap-{leg}")
            checks[f"lap_{leg}"] = bool(
                leg_rows
                and np.hypot(
                    leg_rows[-1]["north"] - target[0], leg_rows[-1]["east"] - target[1]
                )
                < 1
                and any(
                    r["speed"] > 1
                    and (
                        r["yaw_deg_s"] > 10
                        if leg in ("north", "south")
                        else r["yaw_deg_s"] < 5
                    )
                    for r in leg_rows
                )
            )
    if meta["scenario"] == "outside":
        for phase in ("initial", "far"):
            hold = [r for r in rows if r["phase"] == phase][-24:]
            checks[f"{phase}_empty"] = len(hold) == 24 and all(
                r["tracks"] == 0 for r in hold
            )
    result["checks"] = checks
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row, points, extras, unknown, pos = worst
    fig, (ax, history) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for wall in walls:
        ax.plot(wall[:, 1], wall[:, 0], color="0.75", lw=5)
    for key, p in points.items():
        color = (
            "tab:red"
            if key in extras
            else "tab:orange"
            if key in unknown
            else "tab:blue"
        )
        ax.plot(p[:, 1], p[:, 0], color=color, lw=1.4)
        ax.text(*p.mean(axis=0)[::-1], str(key), fontsize=7, color=color)
    ax.scatter(*pos[::-1], marker="x", c="black")
    ax.set(
        aspect="equal",
        xlabel="East (m)",
        ylabel="North (m)",
        title=f"Scan {row['scan']} · {row['phase']}",
    )
    for field in ("tracks", "duplicates", "unassigned"):
        history.plot([r["scan"] for r in rows], [r[field] for r in rows], label=field)
    history.set(xlabel="Recorded scan", ylabel="Wall tracks")
    history.legend()
    fig.savefig(folder / "wall-tracks.png", dpi=150)
    plt.close(fig)
    (folder / "summary.json").write_text(
        json.dumps(result, indent=2, default=float) + "\n"
    )
    print(json.dumps(result, indent=2, default=float))
    return all(checks.values())


class CityOracleTests(unittest.TestCase):
    def test_fragments_duplicates_and_invalid_wall(self):
        walls = np.array([[[0, 0], [0, 10]]])
        parts = [
            [[0, 0], [0, 4]],
            [[0, 6], [0, 10]],
            [[0.3, 1], [0.3, 3]],
            [[2, 1], [2, 3]],
        ]
        assignments = {i: identify(np.array(p), walls) for i, p in enumerate(parts)}
        self.assertEqual(duplicate_ids(assignments), {2})
        self.assertIsNone(assignments[3])

    def test_nearer_wall_hides_the_far_wall(self):
        self.assertEqual(
            visible_faces(
                np.zeros(2), np.array([[[3, -2], [3, 2]], [[6, -2], [6, 2]]])
            ),
            {0},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    raise SystemExit(0 if evaluate(parser.parse_args().folder) else 1)
