"""
Unit tests for src/filtering.py and raw-vs-filtered visualizations (Phase 4).

Tests cover:
- Moving Average filter exact values (centered and causal modes)
- Moving Average parameter validation and edge cases
- Butterworth Low-Pass filter frequency selectivity (passband preservation & stopband attenuation)
- Butterworth cutoff frequency and Nyquist limit validation
- Zero-phase (sosfiltfilt) vs. causal (sosfilt) Butterworth filtering
- DataFrame wrappers (apply_moving_average_to_imu, apply_butterworth_to_imu)
- Quantitative raw vs. filtered comparison metrics (compare_raw_and_filtered)
- Raw vs. filtered comparison plots (accelerometer & gyroscope)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.data_loader import generate_synthetic_imu_dataset
from src.filtering import (
    FilterConfigurationError,
    apply_butterworth_to_imu,
    apply_moving_average_to_imu,
    butterworth_lowpass_filter,
    compare_raw_and_filtered,
    moving_average_filter,
)
from src.visualization import plot_raw_vs_filtered_comparison


def test_moving_average_exact_values() -> None:
    """Verify exact moving average calculations for causal and centered windows."""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)

    # Window size 1 returns identical values
    np.testing.assert_allclose(moving_average_filter(sig, window_size=1), sig)

    # Causal window of 3: [1.0, 1.5, 2.0, 3.0, 4.0]
    causal_out = moving_average_filter(sig, window_size=3, mode="causal")
    np.testing.assert_allclose(causal_out, np.array([1.0, 1.5, 2.0, 3.0, 4.0]))

    # Centered window of 3: [1.5, 2.0, 3.0, 4.0, 4.5]
    centered_out = moving_average_filter(sig, window_size=3, mode="centered")
    np.testing.assert_allclose(centered_out, np.array([1.5, 2.0, 3.0, 4.0, 4.5]))


def test_moving_average_validation_errors() -> None:
    """Verify Moving Average raises FilterConfigurationError on invalid arguments."""
    sig = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(FilterConfigurationError, match="window_size must be >= 1"):
        moving_average_filter(sig, window_size=0)

    with pytest.raises(FilterConfigurationError, match="must be an integer"):
        moving_average_filter(sig, window_size=2.5)  # type: ignore[arg-type]

    with pytest.raises(FilterConfigurationError, match="cannot exceed signal length"):
        moving_average_filter(sig, window_size=10)

    with pytest.raises(FilterConfigurationError, match="Unsupported moving average mode"):
        moving_average_filter(sig, window_size=2, mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(FilterConfigurationError, match="NaN or infinite"):
        moving_average_filter(np.array([1.0, np.nan, 3.0]), window_size=2)

    with pytest.raises(FilterConfigurationError, match="empty"):
        moving_average_filter(np.array([]), window_size=1)


def test_butterworth_frequency_selectivity() -> None:
    """Verify Butterworth LPF preserves 1 Hz passband and attenuates 50 Hz stopband."""
    fs = 200.0
    t = np.arange(0, 1000, dtype=np.float64) / fs  # 5.0 seconds
    low_freq = 1.5 * np.sin(2.0 * np.pi * 1.0 * t)
    high_freq = 1.2 * np.sin(2.0 * np.pi * 50.0 * t)
    composite = low_freq + high_freq

    filtered_zero_phase = butterworth_lowpass_filter(
        composite,
        cutoff_hz=8.0,
        sampling_rate_hz=fs,
        order=4,
        zero_phase=True,
    )
    # Trim 0.2 s boundary transients and verify close match to true 1 Hz component
    interior = slice(40, -40)
    rms_error = float(np.sqrt(np.mean((filtered_zero_phase[interior] - low_freq[interior]) ** 2)))
    assert rms_error < 0.02

    # Verify causal mode also runs and attenuates the 50 Hz component significantly
    filtered_causal = butterworth_lowpass_filter(
        composite,
        cutoff_hz=8.0,
        sampling_rate_hz=fs,
        order=4,
        zero_phase=False,
    )
    assert np.std(filtered_causal[interior]) < np.std(composite[interior])


def test_butterworth_cutoff_and_parameter_validation() -> None:
    """Verify cutoff frequency, Nyquist limit, sampling rate, and order checks."""
    sig = np.ones(100, dtype=np.float64)

    # Cutoff <= 0
    with pytest.raises(FilterConfigurationError, match="strictly positive"):
        butterworth_lowpass_filter(sig, cutoff_hz=0.0, sampling_rate_hz=200.0)

    with pytest.raises(FilterConfigurationError, match="strictly positive"):
        butterworth_lowpass_filter(sig, cutoff_hz=-5.0, sampling_rate_hz=200.0)

    # Cutoff >= Nyquist (100 Hz for fs = 200 Hz)
    with pytest.raises(FilterConfigurationError, match="Nyquist"):
        butterworth_lowpass_filter(sig, cutoff_hz=100.0, sampling_rate_hz=200.0)

    with pytest.raises(FilterConfigurationError, match="Nyquist"):
        butterworth_lowpass_filter(sig, cutoff_hz=120.0, sampling_rate_hz=200.0)

    # Invalid sampling rate
    with pytest.raises(FilterConfigurationError, match="sampling_rate_hz"):
        butterworth_lowpass_filter(sig, cutoff_hz=10.0, sampling_rate_hz=0.0)

    # Invalid order
    with pytest.raises(FilterConfigurationError, match="order"):
        butterworth_lowpass_filter(sig, cutoff_hz=10.0, sampling_rate_hz=200.0, order=0)

    # Signal too short for zero-phase filtfilt
    with pytest.raises(FilterConfigurationError, match="too short"):
        butterworth_lowpass_filter(np.ones(10), cutoff_hz=10.0, sampling_rate_hz=200.0, order=4)


def test_imu_dataframe_filtering_and_comparison(tmp_path: Path) -> None:
    """Verify DataFrame filtering, comparison metrics, and comparison plots."""
    raw_df = generate_synthetic_imu_dataset(duration_seconds=4.0, sampling_rate_hz=200.0, seed=42)

    ma_df = apply_moving_average_to_imu(raw_df, window_size=11, mode="centered")
    bw_df = apply_butterworth_to_imu(raw_df, cutoff_hz=6.0, sampling_rate_hz=200.0, order=4)

    ma_comp = compare_raw_and_filtered(raw_df, ma_df)
    bw_comp = compare_raw_and_filtered(raw_df, bw_df)

    # High-frequency noise should be reduced by > 60% on all 6 axes
    assert np.all(ma_comp["hf_noise_reduction_pct"].to_numpy() > 60.0)
    assert np.all(bw_comp["hf_noise_reduction_pct"].to_numpy() > 75.0)
    # Underlying motion trajectory correlation should remain high (> 0.90)
    assert np.all(bw_comp["correlation"].to_numpy() > 0.90)

    filtered_map = {
        "Moving Average (w=11)": ma_df,
        "Butterworth LPF (fc=6 Hz, order=4)": bw_df,
    }
    accel_plot = plot_raw_vs_filtered_comparison(
        raw_df,
        filtered_map,
        sensor_group="accelerometer",
        output_path=tmp_path / "accel_comp.png",
    )
    gyro_plot = plot_raw_vs_filtered_comparison(
        raw_df,
        filtered_map,
        sensor_group="gyroscope",
        output_path=tmp_path / "gyro_comp.png",
    )
    assert accel_plot.exists() and accel_plot.stat().st_size > 5000
    assert gyro_plot.exists() and gyro_plot.stat().st_size > 5000
