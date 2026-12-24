"""
Spectral (PSD/FFT) and Static Segment Analysis module for VIO Data Analyzer.

Provides:
- Welch Power Spectral Density (PSD) estimation per IMU axis
- Dominant resonance / rotor-vibration peak detection
- 95% cumulative signal power bandwidth & Butterworth cutoff recommendation
- Automatic static (stationary) segment detection for initial gyroscope bias
  estimation and gravity-aligned roll/pitch initialization
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch

IMU_SENSOR_COLUMNS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")


@dataclass(frozen=True)
class SpectralPeak:
    """A dominant spectral peak detected in an IMU axis PSD."""

    frequency_hz: float
    psd_value: float
    db_above_floor: float


@dataclass(frozen=True)
class AxisPSDResult:
    """Power Spectral Density analysis result for a single IMU axis."""

    axis: str
    unit: str
    frequencies_hz: np.ndarray
    psd: np.ndarray
    noise_floor_psd: float
    bandwidth_95_hz: float
    dominant_peaks: list[SpectralPeak]


@dataclass(frozen=True)
class StaticSegmentReport:
    """Summary of detected stationary segments and initial IMU alignment."""

    total_samples: int
    static_sample_count: int
    static_fraction: float
    longest_static_duration_s: float
    estimated_gyro_bias: tuple[float, float, float]
    estimated_initial_roll_deg: float
    estimated_initial_pitch_deg: float
    static_mask: np.ndarray


def compute_axis_psd(
    values: np.ndarray | pd.Series,
    sampling_rate_hz: float,
    axis_name: str,
    unit: str = "",
    nperseg: int = 512,
    top_k_peaks: int = 3,
    min_peak_prominence_db: float = 6.0,
) -> AxisPSDResult:
    """
    Compute Welch Power Spectral Density (PSD) and detect dominant frequency peaks.

    Parameters
    ----------
    values : np.ndarray | pd.Series
        1D finite sensor signal.
    sampling_rate_hz : float
        Sampling frequency in Hz (> 0).
    axis_name : str
        Axis identifier (e.g., ``"ax"``, ``"gz"``).
    unit : str, default ""
        Physical unit string.
    nperseg : int, default 512
        Segment length for Welch's method (automatically clamped to signal length).
    top_k_peaks : int, default 3
        Maximum number of dominant peaks to return.
    min_peak_prominence_db : float, default 6.0
        Minimum prominence in dB above local neighbors to qualify as a peak.

    Returns
    -------
    AxisPSDResult
        Frequencies, PSD values, noise floor, 95% power bandwidth, and peaks.
    """
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 8:
        raise ValueError(f"Axis '{axis_name}' must be 1D with at least 8 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Axis '{axis_name}' contains non-finite values.")

    # Remove DC offset (e.g., gravity on az) so low-frequency bins do not mask dynamics
    centered = arr - np.mean(arr)
    seg_len = int(min(max(16, nperseg), centered.size))

    freqs, psd = welch(
        centered,
        fs=float(sampling_rate_hz),
        nperseg=seg_len,
        noverlap=seg_len // 2,
        scaling="density",
    )

    eps = 1e-24
    psd_safe = np.maximum(psd, eps)
    psd_db = 10.0 * np.log10(psd_safe)
    noise_floor_psd = float(np.median(psd_safe))
    noise_floor_db = 10.0 * np.log10(noise_floor_psd)

    total_power = float(np.sum(psd_safe))
    if total_power > 0.0:
        cum_power = np.cumsum(psd_safe) / total_power
        idx_95 = int(np.searchsorted(cum_power, 0.95))
        idx_95 = min(idx_95, freqs.size - 1)
        bw_95 = float(freqs[idx_95])
    else:
        bw_95 = 0.0

    peak_indices, _ = find_peaks(psd_db, prominence=min_peak_prominence_db)
    sorted_peaks = sorted(peak_indices, key=lambda i: float(psd_safe[i]), reverse=True)[:top_k_peaks]
    peaks = [
        SpectralPeak(
            frequency_hz=float(freqs[i]),
            psd_value=float(psd_safe[i]),
            db_above_floor=float(psd_db[i] - noise_floor_db),
        )
        for i in sorted_peaks
        if freqs[i] > 0.0
    ]

    return AxisPSDResult(
        axis=axis_name,
        unit=unit,
        frequencies_hz=freqs,
        psd=psd_safe,
        noise_floor_psd=noise_floor_psd,
        bandwidth_95_hz=bw_95,
        dominant_peaks=peaks,
    )


def analyze_imu_spectrum(
    df: pd.DataFrame,
    sampling_rate_hz: float,
    nperseg: int = 512,
) -> dict[str, AxisPSDResult]:
    """Compute Welch PSD analysis for all 6 IMU axes."""
    units = {
        "ax": "m/s^2",
        "ay": "m/s^2",
        "az": "m/s^2",
        "gx": "rad/s",
        "gy": "rad/s",
        "gz": "rad/s",
    }
    results: dict[str, AxisPSDResult] = {}
    for col in IMU_SENSOR_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"DataFrame missing required column '{col}'.")
        results[col] = compute_axis_psd(
            df[col].to_numpy(dtype=np.float64),
            sampling_rate_hz=sampling_rate_hz,
            axis_name=col,
            unit=units[col],
            nperseg=nperseg,
        )
    return results


def recommend_butterworth_cutoff(
    spectrum_results: dict[str, AxisPSDResult],
    sampling_rate_hz: float,
    min_cutoff_hz: float = 4.0,
    max_nyquist_ratio: float = 0.4,
) -> float:
    """
    Recommend a Butterworth low-pass cutoff frequency from gyroscope 95% power bandwidth.

    Uses gyroscope axes (which lack static gravity offset and track rotational motion)
    and clamps the recommendation to ``[min_cutoff_hz, max_nyquist_ratio * (fs / 2)]``.
    """
    gyro_bws = [
        spectrum_results[ax].bandwidth_95_hz
        for ax in ("gx", "gy", "gz")
        if ax in spectrum_results
    ]
    if not gyro_bws:
        return min_cutoff_hz
    median_bw = float(np.median(gyro_bws))
    nyquist_limit = 0.5 * sampling_rate_hz * max_nyquist_ratio
    return float(np.clip(max(min_cutoff_hz, median_bw), min_cutoff_hz, nyquist_limit))


def detect_static_segments(
    df: pd.DataFrame,
    sampling_rate_hz: float,
    window_seconds: float = 0.5,
    gyro_std_threshold: float = 0.025,
    accel_std_threshold: float = 0.25,
) -> StaticSegmentReport:
    """
    Detect stationary (zero-motion) IMU intervals using sliding-window variance.

    Useful for estimating initial gyroscope bias ``(bg_x, bg_y, bg_z)`` and static
    gravity-aligned roll and pitch angles prior to VIO initialization.
    """
    for col in IMU_SENSOR_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"DataFrame missing required column '{col}'.")

    n = len(df)
    win = max(3, int(round(window_seconds * sampling_rate_hz)))

    gyro_std_norm = np.sqrt(
        df["gx"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
        + df["gy"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
        + df["gz"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
    )
    accel_std_norm = np.sqrt(
        df["ax"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
        + df["ay"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
        + df["az"].rolling(win, center=True, min_periods=1).std().fillna(0.0) ** 2
    )

    static_mask = (
        (gyro_std_norm.to_numpy() <= gyro_std_threshold)
        & (accel_std_norm.to_numpy() <= accel_std_threshold)
    )
    static_count = int(np.sum(static_mask))
    static_fraction = float(static_count / n) if n > 0 else 0.0

    # Longest contiguous static run
    max_run = 0
    cur_run = 0
    for flag in static_mask:
        if flag:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    longest_s = float(max_run / sampling_rate_hz) if sampling_rate_hz > 0 else 0.0

    ref_df = df.loc[static_mask] if static_count >= 5 else df.iloc[: min(n, win)]
    bg_x = float(ref_df["gx"].mean())
    bg_y = float(ref_df["gy"].mean())
    bg_z = float(ref_df["gz"].mean())

    ax_m = float(ref_df["ax"].mean())
    ay_m = float(ref_df["ay"].mean())
    az_m = float(ref_df["az"].mean())
    roll_rad = float(np.arctan2(ay_m, az_m))
    pitch_rad = float(np.arctan2(-ax_m, np.sqrt(ay_m**2 + az_m**2)))

    return StaticSegmentReport(
        total_samples=n,
        static_sample_count=static_count,
        static_fraction=static_fraction,
        longest_static_duration_s=longest_s,
        estimated_gyro_bias=(bg_x, bg_y, bg_z),
        estimated_initial_roll_deg=float(np.degrees(roll_rad)),
        estimated_initial_pitch_deg=float(np.degrees(pitch_rad)),
        static_mask=static_mask,
    )
