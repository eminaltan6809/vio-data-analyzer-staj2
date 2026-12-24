"""
Allan Variance / Allan Deviation (ADEV) module for IMU noise characterization.

Computes overlapping Allan Deviation across logarithmically spaced averaging times
(tau) using cumulative-sum integration in O(N) per cluster size, and extracts
Kalibr / OpenVINS / ESKF continuous-time stochastic noise parameters:
- White Noise / Random Walk (N): sigma(tau = 1 s) [rad/s/sqrt(Hz) or m/s^2/sqrt(Hz)]
- Bias Instability (B): min(sigma(tau)) / 0.66428 [rad/s or m/s^2]
- Rate / Velocity Random Walk (K): +1/2 slope fit at long averaging times
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

IMU_SENSOR_COLUMNS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")
_BIAS_INSTABILITY_FACTOR = 0.66428


@dataclass(frozen=True)
class AllanDeviationResult:
    """Overlapping Allan Deviation curve and extracted IMU stochastic parameters."""

    axis: str
    unit: str
    taus_s: np.ndarray
    adev: np.ndarray
    white_noise_n: float
    bias_instability_b: float
    bias_instability_tau_s: float
    rate_random_walk_k: float


def compute_allan_deviation(
    values: np.ndarray | pd.Series,
    sampling_rate_hz: float,
    axis_name: str,
    unit: str = "",
    num_taus: int = 40,
) -> AllanDeviationResult:
    """
    Compute Overlapping Allan Deviation (OADEV) for a 1D IMU rate/accel signal.

    Parameters
    ----------
    values : np.ndarray | pd.Series
        1D array of IMU measurements (rad/s for gyro, m/s^2 for accel).
    sampling_rate_hz : float
        Nominal sampling rate in Hz (> 0).
    axis_name : str
        Axis identifier (e.g., ``"gx"``, ``"az"``).
    unit : str, default ""
        Physical unit string.
    num_taus : int, default 40
        Number of logarithmically spaced cluster sizes.

    Returns
    -------
    AllanDeviationResult
        Averaging times ``taus_s``, ADEV values ``adev``, and ``N, B, K`` parameters.
    """
    if sampling_rate_hz <= 0.0 or not np.isfinite(sampling_rate_hz):
        raise ValueError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16:
        raise ValueError(f"Axis '{axis_name}' must be 1D with at least 16 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Axis '{axis_name}' contains non-finite values.")

    dt = 1.0 / float(sampling_rate_hz)
    # Integrate rate/accel measurements into phase/velocity theta[k]
    theta = np.concatenate(([0.0], np.cumsum(arr) * dt))
    n = arr.size

    max_m = max(2, n // 4)
    m_candidates = np.unique(
        np.round(np.logspace(0, np.log10(max_m), num=max(8, num_taus))).astype(int)
    )
    m_candidates = m_candidates[(m_candidates >= 1) & (2 * m_candidates < n)]

    taus: list[float] = []
    adevs: list[float] = []

    for m in m_candidates:
        tau = float(m) * dt
        # Overlapping second differences of integrated signal:
        # theta[i + 2m] - 2*theta[i + m] + theta[i]
        diff2 = theta[2 * m :] - 2.0 * theta[m:-m] + theta[: -2 * m]
        if diff2.size == 0:
            continue
        avar = float(np.mean(np.square(diff2)) / (2.0 * tau * tau))
        taus.append(tau)
        adevs.append(float(np.sqrt(max(0.0, avar))))

    taus_arr = np.asarray(taus, dtype=np.float64)
    adev_arr = np.asarray(adevs, dtype=np.float64)

    # White noise N: ADEV(tau = 1 s) via log-log interpolation or -1/2 slope projection
    if taus_arr[0] <= 1.0 <= taus_arr[-1]:
        log_n = float(np.interp(0.0, np.log10(taus_arr), np.log10(np.maximum(adev_arr, 1e-18))))
        white_noise_n = 10.0**log_n
    else:
        # Short record: project from earliest points using -1/2 slope: N = sigma(tau) * sqrt(tau)
        white_noise_n = float(adev_arr[0] * np.sqrt(taus_arr[0]))

    # Bias instability B: minimum of ADEV curve divided by 0.66428
    min_idx = int(np.argmin(adev_arr))
    bias_instability_b = float(adev_arr[min_idx] / _BIAS_INSTABILITY_FACTOR)
    bias_tau = float(taus_arr[min_idx])

    # Rate / Velocity Random Walk K: +1/2 slope at long taus after minimum
    if min_idx < adev_arr.size - 2:
        tail_taus = taus_arr[min_idx + 1 :]
        tail_adev = adev_arr[min_idx + 1 :]
        # sigma(tau) ~ K * sqrt(tau / 3) -> K = sigma(tau) * sqrt(3 / tau)
        k_est = float(np.median(tail_adev * np.sqrt(3.0 / tail_taus)))
    else:
        k_est = 0.0

    return AllanDeviationResult(
        axis=axis_name,
        unit=unit,
        taus_s=taus_arr,
        adev=adev_arr,
        white_noise_n=white_noise_n,
        bias_instability_b=bias_instability_b,
        bias_instability_tau_s=bias_tau,
        rate_random_walk_k=k_est,
    )


def analyze_imu_allan_variance(
    df: pd.DataFrame,
    sampling_rate_hz: float,
    num_taus: int = 40,
) -> dict[str, AllanDeviationResult]:
    """Compute Overlapping Allan Deviation for all 6 IMU axes."""
    units = {
        "ax": "m/s^2",
        "ay": "m/s^2",
        "az": "m/s^2",
        "gx": "rad/s",
        "gy": "rad/s",
        "gz": "rad/s",
    }
    results: dict[str, AllanDeviationResult] = {}
    for col in IMU_SENSOR_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"DataFrame missing required column '{col}'.")
        results[col] = compute_allan_deviation(
            df[col].to_numpy(dtype=np.float64),
            sampling_rate_hz=sampling_rate_hz,
            axis_name=col,
            unit=units[col],
            num_taus=num_taus,
        )
    return results


def export_kalibr_noise_params(adev_results: dict[str, AllanDeviationResult]) -> dict[str, float]:
    """
    Aggregate per-axis Allan Deviation parameters into Kalibr / OpenVINS YAML-style values.

    Returns mean continuous-time noise parameters across X/Y/Z axes:
    - ``gyroscope_noise_density`` [rad/s/sqrt(Hz)]
    - ``gyroscope_random_walk`` [rad/s^2/sqrt(Hz)]
    - ``accelerometer_noise_density`` [m/s^2/sqrt(Hz)]
    - ``accelerometer_random_walk`` [m/s^3/sqrt(Hz)]
    """
    g_axes = [adev_results[c] for c in ("gx", "gy", "gz") if c in adev_results]
    a_axes = [adev_results[c] for c in ("ax", "ay", "az") if c in adev_results]

    return {
        "gyroscope_noise_density": float(np.mean([r.white_noise_n for r in g_axes])) if g_axes else 0.0,
        "gyroscope_random_walk": float(np.mean([r.rate_random_walk_k for r in g_axes])) if g_axes else 0.0,
        "gyroscope_bias_instability": float(np.mean([r.bias_instability_b for r in g_axes])) if g_axes else 0.0,
        "accelerometer_noise_density": float(np.mean([r.white_noise_n for r in a_axes])) if a_axes else 0.0,
        "accelerometer_random_walk": float(np.mean([r.rate_random_walk_k for r in a_axes])) if a_axes else 0.0,
        "accelerometer_bias_instability": float(np.mean([r.bias_instability_b for r in a_axes])) if a_axes else 0.0,
    }
