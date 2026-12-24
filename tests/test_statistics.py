"""
Unit tests for src/statistics.py, src/imu_analysis.py, and Phase 3 visualizations.

Tests cover:
- Exact mean, std, min, median, max, RMS, and peak-to-peak calculations
- High-frequency noise std and spectral noise density estimation
- Multi-axis IMU statistics table (including 3D norms accel_norm & gyro_norm)
- Sampling interval analysis and missing measurement / dropout gap detection
- Complete IMU analysis pipeline (analyze_imu_data & format_analysis_report)
- Generation of accelerometer, gyroscope, sampling interval, and statistical plots
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_loader import generate_synthetic_imu_dataset
from src.imu_analysis import (
    analyze_imu_data,
    analyze_sampling_intervals,
    format_analysis_report,
)
from src.statistics import compute_axis_statistics, compute_imu_statistics_table
from src.visualization import (
    plot_accelerometer_timeseries,
    plot_gyroscope_timeseries,
    plot_sampling_intervals,
    plot_statistical_distributions,
)


def test_compute_axis_statistics_exact_values() -> None:
    """Verify descriptive statistics on a known deterministic array."""
    arr = np.array([-2.0, 0.0, 2.0, 4.0], dtype=np.float64)
    stats = compute_axis_statistics(arr, axis_name="ax", unit="m/s^2", sampling_rate_hz=100.0)

    assert stats.axis == "ax"
    assert stats.unit == "m/s^2"
    assert stats.count == 4
    assert pytest.approx(stats.mean) == 1.0
    assert pytest.approx(stats.std) == np.std(arr, ddof=1)
    assert pytest.approx(stats.min) == -2.0
    assert pytest.approx(stats.median) == 1.0
    assert pytest.approx(stats.max) == 4.0
    assert pytest.approx(stats.rms) == np.sqrt(np.mean(arr**2))
    assert pytest.approx(stats.peak_to_peak) == 6.0
    # diffs are [2.0, 2.0, 2.0] -> std(diffs) == 0.0
    assert pytest.approx(stats.high_freq_noise_std) == 0.0
    assert pytest.approx(stats.noise_density) == 0.0


def test_compute_axis_statistics_white_noise_estimator() -> None:
    """Verify first-difference white noise std estimator recovers injected Gaussian sigma."""
    rng = np.random.default_rng(12345)
    true_sigma = 0.08
    fs = 200.0
    t = np.arange(5000, dtype=np.float64) / fs
    # Slow 0.5 Hz motion + Gaussian white noise
    signal = 1.5 * np.sin(2.0 * np.pi * 0.5 * t) + rng.normal(0.0, true_sigma, size=t.size)

    stats = compute_axis_statistics(signal, axis_name="ax", unit="m/s^2", sampling_rate_hz=fs)
    assert pytest.approx(stats.high_freq_noise_std, rel=0.05) == true_sigma
    assert pytest.approx(stats.noise_density, rel=0.05) == true_sigma / np.sqrt(fs)


def test_compute_axis_statistics_edge_cases() -> None:
    """Verify edge cases (single element, empty/NaN array, 2D array)."""
    single = compute_axis_statistics(np.array([5.0]), axis_name="gz", unit="rad/s")
    assert single.count == 1
    assert single.std == 0.0
    assert single.high_freq_noise_std == 0.0

    with pytest.raises(ValueError, match="no finite numeric"):
        compute_axis_statistics(np.array([np.nan, np.inf]), axis_name="ax")

    with pytest.raises(ValueError, match="1D array"):
        compute_axis_statistics(np.zeros((2, 2)), axis_name="ax")


def test_compute_imu_statistics_table() -> None:
    """Verify statistics table includes all 6 axes plus accel_norm and gyro_norm."""
    df = generate_synthetic_imu_dataset(duration_seconds=2.0, sampling_rate_hz=200.0, seed=42)
    table = compute_imu_statistics_table(df, sampling_rate_hz=200.0)

    expected_rows = ["ax", "ay", "az", "accel_norm", "gx", "gy", "gz", "gyro_norm"]
    assert list(table.index) == expected_rows
    assert 9.5 < float(table.loc["accel_norm", "mean"]) < 10.2
    assert float(table.loc["gyro_norm", "min"]) >= 0.0


def test_analyze_sampling_intervals_and_gap_detection() -> None:
    """Verify dropout gap detection and missing sample count estimation."""
    # 200 Hz uniform timestamps (dt = 0.005 s)
    t = np.arange(0, 100, dtype=np.float64) * 0.005
    # Drop index 20 (1 missing sample -> dt = 0.010 s) and indices 50, 51, 52 (3 missing -> dt = 0.020 s)
    t_with_gaps = np.delete(t, [20, 50, 51, 52])

    analysis = analyze_sampling_intervals(t_with_gaps, gap_threshold_factor=1.5)
    assert pytest.approx(analysis.estimated_rate_hz) == 200.0
    assert analysis.detected_gap_count == 2
    assert analysis.estimated_missing_samples == 4  # 1 + 3 dropped samples

    with pytest.raises(ValueError, match="gap_threshold_factor"):
        analyze_sampling_intervals(t, gap_threshold_factor=1.0)


def test_analyze_imu_data_and_plots(tmp_path: Path) -> None:
    """Verify end-to-end IMU analysis report and Phase 3 plot generation."""
    df = generate_synthetic_imu_dataset(duration_seconds=3.0, sampling_rate_hz=200.0, seed=42)
    result = analyze_imu_data(df)
    report_str = format_analysis_report(result)

    assert "IMU SENSOR DATA ANALYSIS SUMMARY" in report_str
    assert 9.5 < result.gravity_magnitude_estimate < 10.1

    p1 = plot_accelerometer_timeseries(df, tmp_path / "accel.png")
    p2 = plot_gyroscope_timeseries(df, tmp_path / "gyro.png")
    p3 = plot_sampling_intervals(df, tmp_path / "dt.png")
    p4 = plot_statistical_distributions(df, tmp_path / "stats.png")

    for plot_path in (p1, p2, p3, p4):
        assert plot_path.exists()
        assert plot_path.stat().st_size > 5000
