"""
Signal Filtering module for VIO Data Analyzer.

Implements configurable time-domain and frequency-domain digital filters for IMU
signals, completely independent of the CSV data loader:
1. Moving Average Filter (centered zero-phase or causal sliding window)
2. Butterworth Low-Pass Filter (second-order sections ``scipy.signal.butter`` with
   zero-phase ``sosfiltfilt`` offline mode or causal ``sosfilt`` real-time mode)
3. Quantitative Raw vs. Filtered Signal Comparison & Limitations Summary

Engineering Limitations in VIO Systems
--------------------------------------
- **Moving Average Filter**:
  - Frequency response is a Dirichlet / sinc kernel with high sidelobes (~-13 dB),
    providing poor stopband attenuation compared to a maximally flat Butterworth filter.
  - A causal window of length ``W`` introduces a constant group delay of
    ``(W - 1) / (2 * fs)`` seconds, which desynchronizes IMU measurements from camera
    frame timestamps if not compensated.
- **Butterworth Low-Pass Filter**:
  - Maximally flat passband magnitude response, but a causal IIR implementation
    (``zero_phase=False``, ``sosfilt``) introduces non-linear phase distortion and
    frequency-dependent group delay near the cutoff frequency ``fc``.
  - Zero-phase forward-backward filtering (``zero_phase=True``, ``sosfiltfilt``)
    eliminates phase lag (0 rad phase shift) and doubles the effective filter order,
    but is strictly **non-causal** (requires future samples) and therefore can only
    be used for offline post-processing/inspection, not real-time VIO state propagation.
  - Over-filtering (setting ``fc`` too low) attenuates true high-frequency rotational
    and translational dynamics, degrading IMU integration accuracy during agile maneuvers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.signal import (
    butter,
    filtfilt,
    group_delay,
    iirnotch,
    lfilter,
    medfilt,
    sos2tf,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
)

IMU_SENSOR_COLUMNS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")


class FilterConfigurationError(ValueError):
    """Exception raised when filter parameters (window size, cutoff, fs, order) are invalid."""


@dataclass(frozen=True)
class FilterComparisonMetrics:
    """Quantitative comparison between a raw 1D signal and its filtered counterpart."""

    axis: str
    raw_std: float
    filtered_std: float
    residual_rms: float
    residual_std: float
    raw_hf_noise_std: float
    filtered_hf_noise_std: float
    hf_noise_reduction_pct: float
    correlation: float
    max_abs_diff: float


def moving_average_filter(
    signal: np.ndarray | pd.Series,
    window_size: int = 5,
    mode: Literal["centered", "causal"] = "centered",
) -> np.ndarray:
    """
    Apply a 1D Moving Average filter to a numeric signal.

    Parameters
    ----------
    signal : np.ndarray | pd.Series
        1D array of finite sensor measurements.
    window_size : int, default 5
        Sliding window length in samples (must be an integer >= 1).
    mode : {"centered", "causal"}, default "centered"
        - ``"centered"``: Symmetric window centered on each sample (zero phase shift
          for odd window sizes; uses min_periods=1 at boundaries).
        - ``"causal"``: Trailing window using only current and past samples
          (real-time causal; introduces group delay of ``(window_size - 1) / 2`` samples).

    Returns
    -------
    np.ndarray
        Filtered 1D float64 numpy array of the same length as ``signal``.
    """
    if not isinstance(window_size, (int, np.integer)) or isinstance(window_size, bool):
        raise FilterConfigurationError("window_size must be an integer.")
    if window_size < 1:
        raise FilterConfigurationError(
            f"window_size must be >= 1, got {window_size}."
        )
    if mode not in ("centered", "causal"):
        raise FilterConfigurationError(
            f"Unsupported moving average mode '{mode}'. Choose 'centered' or 'causal'."
        )

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise FilterConfigurationError(f"Expected 1D signal array, got {arr.ndim}D.")
    if arr.size == 0:
        raise FilterConfigurationError("Cannot filter an empty signal array.")
    if not np.all(np.isfinite(arr)):
        raise FilterConfigurationError("Input signal contains NaN or infinite values.")

    if window_size > arr.size:
        raise FilterConfigurationError(
            f"window_size ({window_size}) cannot exceed signal length ({arr.size})."
        )

    if window_size == 1:
        return arr.copy()

    series = pd.Series(arr)
    center_flag = mode == "centered"
    filtered = series.rolling(
        window=int(window_size),
        min_periods=1,
        center=center_flag,
    ).mean()
    return filtered.to_numpy(dtype=np.float64)


def butterworth_lowpass_filter(
    signal: np.ndarray | pd.Series,
    cutoff_hz: float,
    sampling_rate_hz: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Apply a digital Butterworth Low-Pass Filter using second-order sections (SOS).

    Parameters
    ----------
    signal : np.ndarray | pd.Series
        1D array of finite sensor measurements.
    cutoff_hz : float
        -3 dB cutoff frequency in Hz. Must satisfy ``0 < cutoff_hz < 0.5 * sampling_rate_hz``.
    sampling_rate_hz : float
        Sampling frequency in Hz (must be > 0).
    order : int, default 4
        Filter order (must be an integer >= 1 and <= 12).
    zero_phase : bool, default True
        If ``True``, applies forward-backward filtering (``scipy.signal.sosfiltfilt``)
        for zero phase distortion (offline analysis). If ``False``, applies causal
        forward-only filtering (``scipy.signal.sosfilt``) initialized with steady-state
        step response ``sosfilt_zi`` to minimize startup transients.

    Returns
    -------
    np.ndarray
        Filtered 1D float64 numpy array of the same length as ``signal``.
    """
    if sampling_rate_hz is None or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0.0:
        raise FilterConfigurationError(
            f"sampling_rate_hz must be a positive finite number, got {sampling_rate_hz}."
        )

    nyquist_hz = 0.5 * float(sampling_rate_hz)
    if cutoff_hz is None or not np.isfinite(cutoff_hz) or cutoff_hz <= 0.0:
        raise FilterConfigurationError(
            f"cutoff_hz must be strictly positive (> 0 Hz), got {cutoff_hz}."
        )
    if cutoff_hz >= nyquist_hz:
        raise FilterConfigurationError(
            f"cutoff_hz ({cutoff_hz} Hz) must be strictly less than the Nyquist frequency "
            f"({nyquist_hz} Hz for sampling_rate_hz={sampling_rate_hz} Hz)."
        )

    if not isinstance(order, (int, np.integer)) or isinstance(order, bool) or order < 1 or order > 12:
        raise FilterConfigurationError(
            f"Filter order must be an integer between 1 and 12, got {order}."
        )

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise FilterConfigurationError(f"Expected 1D signal array, got {arr.ndim}D.")
    if arr.size == 0:
        raise FilterConfigurationError("Cannot filter an empty signal array.")
    if not np.all(np.isfinite(arr)):
        raise FilterConfigurationError("Input signal contains NaN or infinite values.")

    min_len = 3 * (2 * int(order) + 1)
    if zero_phase and arr.size <= min_len:
        raise FilterConfigurationError(
            f"Signal length ({arr.size}) is too short for zero-phase Butterworth filter "
            f"of order {order} (requires > {min_len} samples)."
        )

    sos = butter(
        N=int(order),
        Wn=float(cutoff_hz),
        btype="lowpass",
        analog=False,
        output="sos",
        fs=float(sampling_rate_hz),
    )

    if zero_phase:
        return np.asarray(sosfiltfilt(sos, arr), dtype=np.float64)

    zi = sosfilt_zi(sos) * arr[0]
    filtered, _ = sosfilt(sos, arr, zi=zi)
    return np.asarray(filtered, dtype=np.float64)


def apply_moving_average_to_imu(
    df: pd.DataFrame,
    window_size: int = 5,
    mode: Literal["centered", "causal"] = "centered",
    columns: tuple[str, ...] = IMU_SENSOR_COLUMNS,
) -> pd.DataFrame:
    """
    Apply the Moving Average filter to all specified IMU sensor columns in a DataFrame.

    Preserves ``timestamp`` and any non-target columns unchanged.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise FilterConfigurationError(f"DataFrame missing target columns: {missing}")

    out_df = df.copy()
    for col in columns:
        out_df[col] = moving_average_filter(
            df[col].to_numpy(dtype=np.float64),
            window_size=window_size,
            mode=mode,
        )
    return out_df


def apply_butterworth_to_imu(
    df: pd.DataFrame,
    cutoff_hz: float,
    sampling_rate_hz: float,
    order: int = 4,
    zero_phase: bool = True,
    columns: tuple[str, ...] = IMU_SENSOR_COLUMNS,
) -> pd.DataFrame:
    """
    Apply the Butterworth Low-Pass filter to all specified IMU sensor columns in a DataFrame.

    Preserves ``timestamp`` and any non-target columns unchanged.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise FilterConfigurationError(f"DataFrame missing target columns: {missing}")

    out_df = df.copy()
    for col in columns:
        out_df[col] = butterworth_lowpass_filter(
            df[col].to_numpy(dtype=np.float64),
            cutoff_hz=cutoff_hz,
            sampling_rate_hz=sampling_rate_hz,
            order=order,
            zero_phase=zero_phase,
        )
    return out_df


def compare_raw_and_filtered(
    raw_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    columns: tuple[str, ...] = IMU_SENSOR_COLUMNS,
) -> pd.DataFrame:
    """
    Compute quantitative comparison metrics between raw and filtered IMU DataFrames.

    Metrics per axis:
    - ``raw_std``, ``filtered_std``: Total signal standard deviation
    - ``residual_rms``, ``residual_std``: RMS and std of removed component ``(raw - filtered)``
    - ``raw_hf_noise_std``, ``filtered_hf_noise_std``: First-difference high-frequency noise std
    - ``hf_noise_reduction_pct``: Percentage reduction in high-frequency sample-to-sample noise
    - ``correlation``: Pearson correlation coefficient between raw and filtered signals
    - ``max_abs_diff``: Maximum absolute point-wise difference

    Returns
    -------
    pd.DataFrame
        Comparison metrics table indexed by ``axis``.
    """
    records: list[dict[str, float | str]] = []
    for col in columns:
        if col not in raw_df.columns or col not in filtered_df.columns:
            raise FilterConfigurationError(f"Column '{col}' missing from comparison DataFrames.")

        r = raw_df[col].to_numpy(dtype=np.float64)
        f = filtered_df[col].to_numpy(dtype=np.float64)
        if r.shape != f.shape:
            raise FilterConfigurationError(
                f"Shape mismatch for column '{col}': {r.shape} vs {f.shape}."
            )

        residual = r - f
        raw_std = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
        filt_std = float(np.std(f, ddof=1)) if f.size > 1 else 0.0
        res_rms = float(np.sqrt(np.mean(np.square(residual))))
        res_std = float(np.std(residual, ddof=1)) if residual.size > 1 else 0.0

        raw_hf = float(np.std(np.diff(r), ddof=1) / np.sqrt(2.0)) if r.size > 2 else 0.0
        filt_hf = float(np.std(np.diff(f), ddof=1) / np.sqrt(2.0)) if f.size > 2 else 0.0
        if raw_hf > 0.0:
            hf_red_pct = float(((raw_hf - filt_hf) / raw_hf) * 100.0)
        else:
            hf_red_pct = 0.0

        if raw_std > 0.0 and filt_std > 0.0:
            corr = float(np.corrcoef(r, f)[0, 1])
        else:
            corr = 1.0

        max_diff = float(np.max(np.abs(residual)))

        metric = FilterComparisonMetrics(
            axis=col,
            raw_std=raw_std,
            filtered_std=filt_std,
            residual_rms=res_rms,
            residual_std=res_std,
            raw_hf_noise_std=raw_hf,
            filtered_hf_noise_std=filt_hf,
            hf_noise_reduction_pct=hf_red_pct,
            correlation=corr,
            max_abs_diff=max_diff,
        )
        records.append(asdict(metric))

    return pd.DataFrame(records).set_index("axis")


def notch_filter(
    signal: np.ndarray | pd.Series,
    notch_freq_hz: float,
    sampling_rate_hz: float,
    quality_factor: float = 30.0,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Apply a 2nd-order IIR Notch (band-stop) filter to attenuate narrowband vibration.

    Ideal for removing a specific rotor/motor harmonic frequency (e.g., 50 Hz or 80 Hz)
    without attenuating the rest of the IMU passband.
    """
    if sampling_rate_hz is None or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0.0:
        raise FilterConfigurationError(f"sampling_rate_hz must be positive, got {sampling_rate_hz}.")
    nyquist_hz = 0.5 * float(sampling_rate_hz)
    if notch_freq_hz is None or not np.isfinite(notch_freq_hz) or not (0.0 < notch_freq_hz < nyquist_hz):
        raise FilterConfigurationError(
            f"notch_freq_hz ({notch_freq_hz} Hz) must satisfy 0 < f0 < {nyquist_hz} Hz."
        )
    if quality_factor is None or not np.isfinite(quality_factor) or quality_factor <= 0.0:
        raise FilterConfigurationError(f"quality_factor must be positive, got {quality_factor}.")

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 12:
        raise FilterConfigurationError("Input signal must be 1D with at least 12 samples.")
    if not np.all(np.isfinite(arr)):
        raise FilterConfigurationError("Input signal contains NaN or infinite values.")

    b, a = iirnotch(w0=float(notch_freq_hz), Q=float(quality_factor), fs=float(sampling_rate_hz))
    if zero_phase:
        return np.asarray(filtfilt(b, a, arr), dtype=np.float64)
    return np.asarray(lfilter(b, a, arr), dtype=np.float64)


def apply_notch_to_imu(
    df: pd.DataFrame,
    notch_freq_hz: float,
    sampling_rate_hz: float,
    quality_factor: float = 30.0,
    zero_phase: bool = True,
    columns: tuple[str, ...] = IMU_SENSOR_COLUMNS,
) -> pd.DataFrame:
    """Apply the IIR Notch filter to all specified IMU sensor columns in a DataFrame."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise FilterConfigurationError(f"DataFrame missing target columns: {missing}")

    out_df = df.copy()
    for col in columns:
        out_df[col] = notch_filter(
            df[col].to_numpy(dtype=np.float64),
            notch_freq_hz=notch_freq_hz,
            sampling_rate_hz=sampling_rate_hz,
            quality_factor=quality_factor,
            zero_phase=zero_phase,
        )
    return out_df


def median_filter_signal(
    signal: np.ndarray | pd.Series,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Apply a 1D Median filter to reject impulsive sensor spikes/outliers.

    Parameters
    ----------
    signal : np.ndarray | pd.Series
        1D finite sensor array.
    kernel_size : int, default 5
        Odd positive integer window size.
    """
    if not isinstance(kernel_size, (int, np.integer)) or isinstance(kernel_size, bool):
        raise FilterConfigurationError("kernel_size must be an integer.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise FilterConfigurationError(f"kernel_size must be a positive odd integer, got {kernel_size}.")

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise FilterConfigurationError("Input signal must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise FilterConfigurationError("Input signal contains NaN or infinite values.")
    if kernel_size > arr.size:
        raise FilterConfigurationError(
            f"kernel_size ({kernel_size}) cannot exceed signal length ({arr.size})."
        )

    return np.asarray(medfilt(arr, kernel_size=int(kernel_size)), dtype=np.float64)


def apply_median_to_imu(
    df: pd.DataFrame,
    kernel_size: int = 5,
    columns: tuple[str, ...] = IMU_SENSOR_COLUMNS,
) -> pd.DataFrame:
    """Apply the 1D Median filter to all specified IMU sensor columns in a DataFrame."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise FilterConfigurationError(f"DataFrame missing target columns: {missing}")

    out_df = df.copy()
    for col in columns:
        out_df[col] = median_filter_signal(
            df[col].to_numpy(dtype=np.float64),
            kernel_size=kernel_size,
        )
    return out_df


def compute_butterworth_group_delay(
    cutoff_hz: float,
    sampling_rate_hz: float,
    order: int = 4,
    n_freqs: int = 256,
) -> dict[str, np.ndarray | float]:
    """
    Compute theoretical group delay (in samples and milliseconds) of a causal
    Butterworth low-pass filter across frequency.

    Returns ``frequencies_hz``, ``delay_samples``, ``delay_ms``, and ``passband_mean_delay_ms``.
    """
    if sampling_rate_hz <= 0.0 or not (0.0 < cutoff_hz < 0.5 * sampling_rate_hz):
        raise FilterConfigurationError("Invalid cutoff_hz or sampling_rate_hz for group delay.")

    sos = butter(
        N=int(order),
        Wn=float(cutoff_hz),
        btype="lowpass",
        analog=False,
        output="sos",
        fs=float(sampling_rate_hz),
    )
    b, a = sos2tf(sos)
    w, gd = group_delay((b, a), w=n_freqs, fs=float(sampling_rate_hz))
    delay_ms = (gd / float(sampling_rate_hz)) * 1000.0
    passband_mask = w <= cutoff_hz
    passband_mean_ms = float(np.mean(delay_ms[passband_mask])) if np.any(passband_mask) else float(delay_ms[0])

    return {
        "frequencies_hz": w,
        "delay_samples": gd,
        "delay_ms": delay_ms,
        "passband_mean_delay_ms": passband_mean_ms,
    }


def estimate_causal_lag_ms(
    reference_signal: np.ndarray | pd.Series,
    causal_signal: np.ndarray | pd.Series,
    sampling_rate_hz: float,
    max_lag_samples: int = 100,
) -> float:
    """
    Empirically estimate the time lag (in ms) of a causal-filtered signal relative
    to a zero-phase reference signal via normalized cross-correlation.
    """
    ref = np.asarray(reference_signal, dtype=np.float64)
    sig = np.asarray(causal_signal, dtype=np.float64)
    if ref.shape != sig.shape or ref.size < 10:
        raise FilterConfigurationError("Signals must have matching 1D shapes with >= 10 samples.")

    ref_c = ref - np.mean(ref)
    sig_c = sig - np.mean(sig)
    lags = np.arange(-max_lag_samples, max_lag_samples + 1)
    best_lag = 0
    best_corr = -np.inf
    for lag in lags:
        if lag > 0:
            r_slice, s_slice = ref_c[:-lag], sig_c[lag:]
        elif lag < 0:
            r_slice, s_slice = ref_c[-lag:], sig_c[:lag]
        else:
            r_slice, s_slice = ref_c, sig_c
        if r_slice.size < 5:
            continue
        denom = float(np.linalg.norm(r_slice) * np.linalg.norm(s_slice))
        corr = float(np.dot(r_slice, s_slice) / denom) if denom > 0 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = int(lag)
    return float((best_lag / float(sampling_rate_hz)) * 1000.0)
