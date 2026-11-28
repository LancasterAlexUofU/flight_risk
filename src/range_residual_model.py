import numpy as np


class RangeResidualModel:
    """
    Learns normal LiDAR residual behavior as a function of range.

    Fit it on known-good data, then call lookup() or z_score() online.
    """

    def __init__(
        self,
        num_bins: int,
        range_min_m: float,
        range_max_m: float,
        min_samples_per_bin: int = 30,
        min_std_m: float = 0.01,
    ):
        if num_bins < 1:
            raise ValueError("num_bins must be at least 1")
        if range_max_m <= range_min_m:
            raise ValueError("range_max_m must be greater than range_min_m")

        self.num_bins = num_bins
        self.range_min_m = range_min_m
        self.range_max_m = range_max_m
        self.min_samples_per_bin = min_samples_per_bin
        self.min_std_m = min_std_m

        # Example for 5 bins over [0, 25]:
        # [0, 5, 10, 15, 20, 25]
        self.edges = np.linspace(range_min_m, range_max_m, num_bins + 1)

        self.counts = None
        self.means = None
        self.stds = None

    def _bin_indices(self, ranges_m: np.ndarray) -> np.ndarray:
        """Return the bin index for each range."""
        if np.any(ranges_m < self.range_min_m) or np.any(ranges_m > self.range_max_m):
            raise ValueError(
                f"Ranges must lie within [{self.range_min_m}, {self.range_max_m}] m"
            )

        # Produces bin indices 0 through num_bins - 1.
        # A point exactly at range_max_m goes into the final bin.
        # `right=False` translation: bins[i-1] <= x < bins[i]
        #
        # self.edges[1:-1] cuts off the first and last entry.
        # These values represent the boundaries.
        # Digitize returns 0 for the lower boundary and
        # len(bins) for the upper boundary. This splits the values
        # into `self.num_bins` instead of `self.num_bins + 1`.
        return np.digitize(ranges_m, self.edges[1:-1], right=False)

    def fit(self, ranges_m: np.ndarray, residuals_m: np.ndarray):
        """
        Fit the mean and standard deviation of residuals in each range bin.

        ranges_m[i] and residuals_m[i] must refer to the same matched LiDAR point.
        """
        if ranges_m.shape != residuals_m.shape:
            raise ValueError("ranges_m and residuals_m must have the same shape")

        bin_ids = self._bin_indices(ranges_m)

        # `np.bincount` counts how many times each non-negative integer
        # occurs. `minlength=self.num_bins` ensures that empty bins
        # show up as zero instead of nothing.
        self.counts = np.bincount(bin_ids, minlength=self.num_bins)
        underfilled = self.counts < self.min_samples_per_bin

        # "If any bins have less than the minimum specified amount"
        if np.any(underfilled):
            bad_bin_ids = np.where(underfilled)[0]

            details = []
            for bin_id in bad_bin_ids:
                lower = self.edges[bin_id]
                upper = self.edges[bin_id + 1]
                count = self.counts[bin_id]

                details.append(
                    f"bin {bin_id} ({lower:.1f}–{upper:.1f} m): {count} samples"
                )

            raise ValueError(
                f"Every bin needs at least {self.min_samples_per_bin} samples. "
                "Underfilled bins: " + "; ".join(details)
            )

        # Adds each bin residual together. Example:
        # bin_ids = [0, 0, 1, 1, 1]
        # residuals_m = [0.01, -0.01, 0.10, 0.04, 0.16]
        # sums = [0.00, 0.30, 0.00]
        #
        # In this example, the zero in the sum would not
        # exist at this stage in our code as we checked earlier.
        sums = np.bincount(bin_ids, weights=residuals_m)
        self.means = sums / self.counts

        # Compute each residual's squared deviation from its bin mean.
        squared_error_from_mean = (residuals_m - self.means[bin_ids]) ** 2

        sum_squared_error = np.bincount(bin_ids, weights=squared_error_from_mean)
        variances = sum_squared_error / self.counts - 1

        self.stds = np.sqrt(variances)

        # Enforce a physically plausible uncertainty floor.
        # Don't want a really good std to skew z-score calculations.
        self.stds = np.maximum(self.stds, self.min_std_m)

    def lookup(self, range_m: float) -> tuple[float, float]:
        """Return the learned healthy statistics appropriate for one range."""
        if self.means is None or self.stds is None:
            raise RuntimeError("Call fit() before lookup().")

        bin_id = int(self._bin_indices(np.array([range_m]))[0])
        return float(self.means[bin_id]), float(self.stds[bin_id])

    def z_score(self, range_m: float, residual_m: float) -> float:
        """
        Return how unusual this residual is for that range.

        z = 0: typical
        |z| = 2: moderately unusual
        |z| >= 3: strongly unusual, under a Gaussian approximation
        """
        mean, std = self.lookup(range_m)
        return (residual_m - mean) / std
