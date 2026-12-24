"""
IMU Analysis module for VIO Data Analyzer.

Provides comprehensive IMU signal analysis including:
- Accelerometer and gyroscope axis and 3D-norm summaries
- Sampling frequency estimation and interval jitter characterization
- Timestamp gap / dropped measurement detection
- High-frequency sensor noise inspection
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.data_loader import estimate_sampling_frequency
from src.statistics import compute_imu_statistics_table


@dataclass(frozen=True)
class SamplingIntervalAnalysis:
    """Detailed timing, jitter, and dropped-sample analysis of IMU timestamps."""

    sample_count: int
    interval_count: int
    duration_seconds: float
    estimated_rate_hz: float
    mean_rate_hz: float
    median_dt_seconds: float
    mean_dt_seconds: float
    std_dt_seconds: float
    min_dt_seconds: float
    max_dt_seconds: float
    jitter_ratio_pct: float
    detected_gap_count: int
    estimated_missing_samples: int
    gap_indices: list[int]


@dataclass(frozen=True)
class IMUAnalysisResult:
    """Complete analysis result for a 6-axis IMU dataset."""

    sampling: SamplingIntervalAnalysis
    statistics_table: pd.DataFrame
    accelerometer_summary: dict[str, dict[str, float]]
    gyroscope_summary: dict[str, dict[str, float]]
    gravity_magnitude_estimate: float


def analyze_sampling_intervals(
    timestamps: np.ndarray | pd.Series,
    gap_threshold_factor: float = 1.5,
) -> SamplingIntervalAnalysis:
    """
    Analyze timestamp intervals, clock jitter, and missing measurement gaps.

    An interval ``dt[i] = t[i+1] - t[i]`` is flagged as a missing-measurement gap
    when ``dt[i] > gap_threshold_factor * median_dt``. The number of dropped samples
    within each gap is estimated as ``max(1, round(dt[i] / median_dt) - 1)``.

    Parameters
    ----------
    timestamps : np.ndarray | pd.Series
        1D sequence of monotonically increasing timestamps in seconds.
    gap_threshold_factor : float, default 1.5
        Multiplier of median ``dt`` above which an interval is flagged as a dropout gap.

    Returns
    -------
    SamplingIntervalAnalysis
        Timing and gap inspection metrics.
    """
    if gap_threshold_factor <= 1.0:
        raise ValueError("gap_threshold_factor must be strictly greater than 1.0.")

    ts = np.asarray(timestamps, dtype=np.float64)
    freq_info = estimate_sampling_frequency(ts)
    dt = np.diff(ts)

    median_dt = freq_info["median_dt"]
    mean_dt = freq_info["mean_dt"]
    std_dt = freq_info["std_dt"]
    mean_rate_hz = float(1.0 / mean_dt) if mean_dt > 0.0 else 0.0
    jitter_ratio_pct = float((std_dt / median_dt) * 100.0) if median_dt > 0.0 else 0.0

    gap_mask = dt > (gap_threshold_factor * median_dt)
    gap_indices = [int(i) for i in np.flatnonzero(gap_mask)]
    detected_gap_count = len(gap_indices)

    estimated_missing = 0
    for idx in gap_indices:
        dropped = max(1, int( round(float(dt[idx]) / median_dt) ) - 1)
        estimated_missing += dropped

    return SamplingIntervalAnalysis(
        sample_count=int(ts.size),
        interval_count=int(dt.size),
        duration_seconds=freq_info["duration"],
        estimated_rate_hz=freq_info["estimated_rate_hz"],
        mean_rate_hz=mean_rate_hz,
        median_dt_seconds=median_dt,
        mean_dt_seconds=mean_dt,
        std_dt_seconds=std_dt,
        min_dt_seconds=freq_info["min_dt"],
        max_dt_seconds=freq_info["max_dt"],
        jitter_ratio_pct=jitter_ratio_pct,
        detected_gap_count=detected_gap_count,
        estimated_missing_samples=estimated_missing,
        gap_indices=gap_indices,
    )


def analyze_imu_data(
    df: pd.DataFrame,
    gap_threshold_factor: float = 1.5,
) -> IMUAnalysisResult:
    """
    Perform complete statistical, timing, and noise analysis on an IMU DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Validated IMU DataFrame with columns ``timestamp, ax, ay, az, gx, gy, gz``.
    gap_threshold_factor : float, default 1.5
        Threshold multiplier for timestamp dropout detection.

    Returns
    -------
    IMUAnalysisResult
        Combined analysis metrics and summary tables.
    """
    required = ("timestamp", "ax", "ay", "az", "gx", "gy", "gz")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    sampling = analyze_sampling_intervals(
        df["timestamp"].to_numpy(),
        gap_threshold_factor=gap_threshold_factor,
    )
    stats_table = compute_imu_statistics_table(
        df,
        sampling_rate_hz=sampling.estimated_rate_hz,
    )

    accel_axes = ("ax", "ay", "az", "accel_norm")
    gyro_axes = ("gx", "gy", "gz", "gyro_norm")
    numeric_cols = [
        "mean",
        "std",
        "min",
        "median",
        "max",
        "rms",
        "peak_to_peak",
        "high_freq_noise_std",
        "noise_density",
    ]

    accel_summary = {
        axis: {col: float(stats_table.loc[axis, col]) for col in numeric_cols}
        for axis in accel_axes
    }
    gyro_summary = {
        axis: {col: float(stats_table.loc[axis, col]) for col in numeric_cols}
        for axis in gyro_axes
    }

    mean_vec = np.array(
        [
            stats_table.loc["ax", "mean"],
            stats_table.loc["ay", "mean"],
            stats_table.loc["az", "mean"],
        ],
        dtype=np.float64,
    )
    gravity_mag = float(np.linalg.norm(mean_vec))

    return IMUAnalysisResult(
        sampling=sampling,
        statistics_table=stats_table,
        accelerometer_summary=accel_summary,
        gyroscope_summary=gyro_summary,
        gravity_magnitude_estimate=gravity_mag,
    )


def format_analysis_report(result: IMUAnalysisResult) -> str:
    """Format an IMUAnalysisResult as a readable engineering summary string."""
    s = result.sampling
    lines = [
        "=" * 72,
        "IMU SENSOR DATA ANALYSIS SUMMARY",
        "=" * 72,
        f"Samples              : {s.sample_count} ({s.duration_seconds:.4f} s)",
        f"Estimated Rate (med) : {s.estimated_rate_hz:.3f} Hz (median dt = {s.median_dt_seconds * 1e3:.4f} ms)",
        f"Mean Rate            : {s.mean_rate_hz:.3f} Hz (mean dt   = {s.mean_dt_seconds * 1e3:.4f} ms)",
        f"Interval Jitter (std): {s.std_dt_seconds * 1e6:.2f} us ({s.jitter_ratio_pct:.3f}% of median dt)",
        f"Min / Max dt         : {s.min_dt_seconds * 1e3:.4f} ms / {s.max_dt_seconds * 1e3:.4f} ms",
        f"Detected Gaps        : {s.detected_gap_count} (est. missing samples: {s.estimated_missing_samples})",
        f"Mean Accel Vector |g|: {result.gravity_magnitude_estimate:.4f} m/s^2",
        "-" * 72,
        "Per-Axis Statistical & Noise Summary:",
    ]

    display_cols = ["unit", "mean", "std", "min", "max", "rms", "high_freq_noise_std", "noise_density"]
    formatted_table = result.statistics_table[display_cols].to_string(float_format=lambda x: f"{x:9.5f}")
    lines.append(formatted_table)
    lines.append("=" * 72)
    return "\n".join(lines)
