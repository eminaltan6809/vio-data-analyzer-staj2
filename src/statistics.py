"""
Statistical Analysis module for VIO Data Analyzer.

Provides descriptive statistics (mean, std, min, max, median, RMS, peak-to-peak)
and high-frequency sensor noise inspection (first-difference white noise std
estimator and noise density per sqrt(Hz)) for IMU accelerometer and gyroscope axes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AxisStatistics:
    """Descriptive and noise statistics for a single sensor axis."""

    axis: str
    unit: str
    count: int
    mean: float
    std: float
    min: float
    median: float
    max: float
    rms: float
    peak_to_peak: float
    high_freq_noise_std: float
    noise_density: float


def compute_axis_statistics(
    values: np.ndarray | pd.Series,
    axis_name: str,
    unit: str = "",
    sampling_rate_hz: float | None = None,
) -> AxisStatistics:
    """
    Compute descriptive and noise statistics for a 1D sensor signal.

    High-frequency white noise standard deviation is estimated from first-order
    differences: ``std(diff(x)) / sqrt(2)``, which attenuates slow motion dynamics
    while isolating sample-to-sample uncorrelated noise. When ``sampling_rate_hz``
    is provided and positive, continuous-time noise density is approximated as
    ``high_freq_noise_std / sqrt(sampling_rate_hz)`` (units / sqrt(Hz)).

    Parameters
    ----------
    values : np.ndarray | pd.Series
        1D array of finite sensor measurements.
    axis_name : str
        Identifier for the axis (e.g., ``"ax"``, ``"gz"``).
    unit : str, default ""
        Physical unit string (e.g., ``"m/s^2"`` or ``"rad/s"``).
    sampling_rate_hz : float | None, default None
        Sampling frequency in Hz used to compute noise density.

    Returns
    -------
    AxisStatistics
        Computed statistics dataclass.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array for axis '{axis_name}', got {arr.ndim}D.")

    finite_arr = arr[np.isfinite(arr)]
    n = int(finite_arr.size)
    if n == 0:
        raise ValueError(f"Axis '{axis_name}' contains no finite numeric measurements.")

    mean_val = float(np.mean(finite_arr))
    std_val = float(np.std(finite_arr, ddof=1)) if n > 1 else 0.0
    min_val = float(np.min(finite_arr))
    median_val = float(np.median(finite_arr))
    max_val = float(np.max(finite_arr))
    rms_val = float(np.sqrt(np.mean(np.square(finite_arr))))
    ptp_val = float(max_val - min_val)

    if n > 2:
        diffs = np.diff(finite_arr)
        hf_noise_std = float(np.std(diffs, ddof=1) / np.sqrt(2.0))
    else:
        hf_noise_std = 0.0

    if sampling_rate_hz is not None and sampling_rate_hz > 0.0:
        noise_density = float(hf_noise_std / np.sqrt(sampling_rate_hz))
    else:
        noise_density = 0.0

    return AxisStatistics(
        axis=axis_name,
        unit=unit,
        count=n,
        mean=mean_val,
        std=std_val,
        min=min_val,
        median=median_val,
        max=max_val,
        rms=rms_val,
        peak_to_peak=ptp_val,
        high_freq_noise_std=hf_noise_std,
        noise_density=noise_density,
    )


def compute_imu_statistics_table(
    df: pd.DataFrame,
    sampling_rate_hz: float | None = None,
) -> pd.DataFrame:
    """
    Compute statistics across all 6 IMU axes plus 3D accelerometer/gyroscope norms.

    Parameters
    ----------
    df : pd.DataFrame
        Validated IMU DataFrame containing ``ax, ay, az, gx, gy, gz``.
    sampling_rate_hz : float | None, default None
        Nominal or estimated sampling rate in Hz.

    Returns
    -------
    pd.DataFrame
        Summary table indexed by axis name.
    """
    required = ("ax", "ay", "az", "gx", "gy", "gz")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required IMU columns: {missing}")

    axis_units = {
        "ax": "m/s^2",
        "ay": "m/s^2",
        "az": "m/s^2",
        "accel_norm": "m/s^2",
        "gx": "rad/s",
        "gy": "rad/s",
        "gz": "rad/s",
        "gyro_norm": "rad/s",
    }

    work_df = df[list(required)].copy()
    work_df["accel_norm"] = np.sqrt(
        np.square(work_df["ax"]) + np.square(work_df["ay"]) + np.square(work_df["az"])
    )
    work_df["gyro_norm"] = np.sqrt(
        np.square(work_df["gx"]) + np.square(work_df["gy"]) + np.square(work_df["gz"])
    )

    records: list[dict[str, float | int | str]] = []
    for col in ("ax", "ay", "az", "accel_norm", "gx", "gy", "gz", "gyro_norm"):
        stat = compute_axis_statistics(
            work_df[col].to_numpy(),
            axis_name=col,
            unit=axis_units[col],
            sampling_rate_hz=sampling_rate_hz,
        )
        records.append(asdict(stat))

    return pd.DataFrame(records).set_index("axis")
