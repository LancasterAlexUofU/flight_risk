"""Motion-conditioned normal statistics for line-map scan discrepancies."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.m2 / (self.count - 1))


class MotionConditionedBaseline:
    """Normalize raw line error against known-good scans at similar motion."""

    VERSION = 1
    TURN_RATE_THRESHOLD_RAD_S = math.radians(10.0)
    FAST_TURN_THRESHOLD_RAD_S = math.radians(45.0)
    FAST_SPEED_THRESHOLD_M_S = 1.5
    MOVING_SPEED_THRESHOLD_M_S = 0.3
    MIN_SAMPLES = 15
    MIN_STD = 0.1

    def __init__(self) -> None:
        self._stats: dict[str, _RunningStats] = {}
        self.pretrained = False

    @classmethod
    def bucket(cls, speed_m_s: float, yaw_rate_rad_s: float) -> str:
        """Select a simple operating-condition group from measured motion."""
        yaw_rate = abs(yaw_rate_rad_s)
        if yaw_rate >= cls.FAST_TURN_THRESHOLD_RAD_S:
            return "fast_turn"
        if yaw_rate >= cls.TURN_RATE_THRESHOLD_RAD_S:
            return "slow_turn"
        if speed_m_s >= cls.FAST_SPEED_THRESHOLD_M_S:
            return "fast_straight"
        if speed_m_s >= cls.MOVING_SPEED_THRESHOLD_M_S:
            return "slow_straight"
        return "stationary"

    def update(self, raw_error: float, speed_m_s: float, yaw_rate_rad_s: float) -> None:
        key = self.bucket(speed_m_s, yaw_rate_rad_s)
        self._stats.setdefault(key, _RunningStats()).update(raw_error)

    def count_for(self, speed_m_s: float, yaw_rate_rad_s: float) -> int:
        stats = self._stats.get(self.bucket(speed_m_s, yaw_rate_rad_s))
        return stats.count if stats else 0

    def z_score(
        self, raw_error: float, speed_m_s: float, yaw_rate_rad_s: float
    ) -> float | None:
        """Return a z-score, or None until this motion bin has enough data."""
        stats = self._stats.get(self.bucket(speed_m_s, yaw_rate_rad_s))
        if stats is None or stats.count < self.MIN_SAMPLES:
            return None
        std = max(stats.std, self.MIN_STD)
        return (raw_error - stats.mean) / std

    @classmethod
    def from_csv(cls, path: str | Path) -> "MotionConditionedBaseline":
        """Train from a labeled known-good scan log with a settled map."""
        return cls.from_csvs([path])

    @classmethod
    def from_csvs(cls, paths: list[str | Path]) -> "MotionConditionedBaseline":
        """Train from known-good scan logs with settled maps."""
        baseline = cls()
        for path in paths:
            with Path(path).open(newline="", encoding="utf-8") as csv_file:
                for row in csv.DictReader(csv_file):
                    try:
                        if (
                            int(row["scan"]) < 30
                            or int(row["map_lines"]) == 0
                            or int(row["matched_lines"]) < 3
                        ):
                            continue
                        baseline.update(
                            float(row["raw_error"]),
                            float(row["speed_mps"]),
                            float(row["yaw_rate_rad_s"]),
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
        baseline.pretrained = True
        return baseline

    @classmethod
    def load(cls, path: str | Path) -> "MotionConditionedBaseline":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != cls.VERSION:
            raise ValueError(
                f"Unsupported line baseline version: {data.get('version')}"
            )
        baseline = cls()
        for key, values in data["bins"].items():
            count = int(values["count"])
            std = float(values["std"])
            baseline._stats[key] = _RunningStats(
                count=count,
                mean=float(values["mean"]),
                m2=(std * std * (count - 1)) if count > 1 else 0.0,
            )
        baseline.pretrained = True
        return baseline

    def save(self, path: str | Path, *, source: str = "") -> None:
        bins = {
            key: {
                "count": stats.count,
                "mean": stats.mean,
                "std": stats.std,
            }
            for key, stats in sorted(self._stats.items())
        }
        data = {
            "version": self.VERSION,
            "source": source,
            "thresholds": {
                "turn_rate_deg_s": 10.0,
                "fast_turn_rate_deg_s": 45.0,
                "fast_speed_m_s": self.FAST_SPEED_THRESHOLD_M_S,
                "moving_speed_m_s": self.MOVING_SPEED_THRESHOLD_M_S,
                "minimum_samples": self.MIN_SAMPLES,
                "minimum_std": self.MIN_STD,
            },
            "bins": bins,
        }
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
