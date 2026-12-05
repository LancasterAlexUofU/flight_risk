"""Build a motion-conditioned baseline from a known-good line-map CSV."""

import argparse
from pathlib import Path

from motion_baseline import MotionConditionedBaseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scan_csv", nargs="+", type=Path, help="known-good test_line_map CSV files"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/line_error_baseline.json"),
        help="where to write the trained baseline",
    )
    args = parser.parse_args()

    baseline = MotionConditionedBaseline.from_csvs(args.scan_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline.save(args.output, source=", ".join(path.name for path in args.scan_csv))
    print(f"Saved motion baseline to {args.output}")
    for name, stats in sorted(baseline._stats.items()):
        print(f"{name}: n={stats.count}, mean={stats.mean:.3f}, std={stats.std:.3f}")


if __name__ == "__main__":
    main()
