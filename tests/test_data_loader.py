"""
Unit tests for src/data_loader.py (Phase 1 & Phase 2).

Tests cover:
- Phase 1 environment verification
- Synthetic IMU dataset generation (standard & EuRoC MAV formats)
- Standard CSV loading and validation
- EuRoC MAV CSV format auto-detection, axis mapping, and nanosecond timestamp handling
- Missing file, empty file, header-only file, and single-row file errors
- Missing required columns error reporting
- Missing values (NaN / blank cells) under 'raise', 'drop', and 'interpolate' policies
- Non-numeric / corrupted cells and infinite values
- Timestamp ordering validation (strictly increasing vs. duplicate / out-of-order timestamps)
- Sampling frequency estimation accuracy and robustness to isolated dropouts
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    STANDARD_COLUMNS,
    DataLoaderError,
    estimate_sampling_frequency,
    generate_synthetic_imu_dataset,
    load_imu_csv,
    save_synthetic_sample_files,
)
from src.main import verify_environment


def test_phase1_environment() -> None:
    """Verify Python >= 3.11 environment and required packages."""
    assert sys.version_info >= (3, 11)
    assert verify_environment() is True


def test_generate_synthetic_imu_dataset() -> None:
    """Verify synthetic dataset generator produces deterministic, valid 6-axis IMU data."""
    df = generate_synthetic_imu_dataset(
        duration_seconds=2.0,
        sampling_rate_hz=200.0,
        seed=42,
        include_timestamp_jitter=True,
    )
    assert list(df.columns) == list(STANDARD_COLUMNS)
    assert len(df) == 401  # 2.0s * 200Hz + 1
    assert np.all(np.diff(df["timestamp"].to_numpy()) > 0.0)
    # Gravity on Z-axis should keep mean az near ~9.81 m/s^2
    assert 9.5 < float(df["az"].mean()) < 10.1

    # Reproducibility check with same seed
    df_repeat = generate_synthetic_imu_dataset(
        duration_seconds=2.0,
        sampling_rate_hz=200.0,
        seed=42,
        include_timestamp_jitter=True,
    )
    pd.testing.assert_frame_equal(df, df_repeat)


def test_save_and_load_synthetic_samples(tmp_path: Path) -> None:
    """Verify saving and loading both standard and EuRoC MAV synthetic sample files."""
    paths = save_synthetic_sample_files(tmp_path)
    assert paths["standard_csv"].exists()
    assert paths["euroc_csv"].exists()

    std_bundle = load_imu_csv(paths["standard_csv"])
    assert std_bundle.report.detected_format == "standard"
    assert std_bundle.report.valid_rows == 2001
    assert std_bundle.report.missing_value_count == 0
    assert std_bundle.report.is_timestamp_monotonic is True
    assert pytest.approx(std_bundle.report.estimated_sampling_rate_hz, rel=1e-2) == 200.0

    euroc_bundle = load_imu_csv(paths["euroc_csv"])
    assert euroc_bundle.report.detected_format == "euroc"
    assert euroc_bundle.report.valid_rows == 2001
    assert euroc_bundle.report.is_timestamp_monotonic is True
    assert pytest.approx(euroc_bundle.report.estimated_sampling_rate_hz, rel=1e-2) == 200.0

    # Verify EuRoC axis mapping matches standard columns (gx/gy/gz and ax/ay/az)
    np.testing.assert_allclose(
        std_bundle.df[["ax", "ay", "az", "gx", "gy", "gz"]].to_numpy(),
        euroc_bundle.df[["ax", "ay", "az", "gx", "gy", "gz"]].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    # Verify relative timestamps match
    np.testing.assert_allclose(
        std_bundle.df["timestamp"].to_numpy(),
        euroc_bundle.df["timestamp"].to_numpy(),
        rtol=1e-7,
        atol=1e-7,
    )


def test_missing_and_empty_files(tmp_path: Path) -> None:
    """Verify descriptive errors for non-existent, empty, header-only, and 1-row files."""
    with pytest.raises(DataLoaderError, match="not found"):
        load_imu_csv(tmp_path / "does_not_exist.csv")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataLoaderError, match="empty"):
        load_imu_csv(empty_file)

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("timestamp,ax,ay,az,gx,gy,gz\n", encoding="utf-8")
    with pytest.raises(DataLoaderError, match="no data rows"):
        load_imu_csv(header_only)

    single_row = tmp_path / "single_row.csv"
    single_row.write_text(
        "timestamp,ax,ay,az,gx,gy,gz\n0.0,0.1,0.2,9.8,0.01,0.02,0.03\n",
        encoding="utf-8",
    )
    with pytest.raises(DataLoaderError, match="Insufficient valid IMU rows"):
        load_imu_csv(single_row)


def test_missing_columns_validation(tmp_path: Path) -> None:
    """Verify missing required columns raise DataLoaderError with column details."""
    bad_schema = tmp_path / "bad_schema.csv"
    bad_schema.write_text(
        "timestamp,ax,ay,gx,gy,gz\n0.0,0.1,0.2,0.01,0.02,0.03\n0.01,0.1,0.2,0.01,0.02,0.03\n",
        encoding="utf-8",
    )
    with pytest.raises(DataLoaderError, match="az"):
        load_imu_csv(bad_schema, dataset_format="standard")

    with pytest.raises(DataLoaderError, match="Unrecognized IMU CSV schema"):
        load_imu_csv(bad_schema, dataset_format="auto")


def test_missing_values_policies(tmp_path: Path) -> None:
    """Verify 'raise', 'drop', and 'interpolate' policies on CSVs with missing values."""
    csv_with_nan = tmp_path / "missing_values.csv"
    csv_with_nan.write_text(
        "timestamp,ax,ay,az,gx,gy,gz\n"
        "0.00,1.0,2.0,9.8,0.1,0.2,0.3\n"
        "0.01,,2.2,9.8,0.1,0.2,0.3\n"
        "0.02,3.0,2.4,9.8,0.1,,0.3\n"
        "0.03,4.0,2.6,9.8,0.1,0.2,0.3\n",
        encoding="utf-8",
    )

    # Policy 1: raise
    with pytest.raises(DataLoaderError, match="missing value"):
        load_imu_csv(csv_with_nan, missing_policy="raise")

    # Policy 2: drop
    dropped_bundle = load_imu_csv(csv_with_nan, missing_policy="drop")
    assert dropped_bundle.report.total_rows_raw == 4
    assert dropped_bundle.report.valid_rows == 2
    assert dropped_bundle.report.missing_value_count == 2
    assert dropped_bundle.report.missing_by_column["ax"] == 1
    assert dropped_bundle.report.missing_by_column["gy"] == 1
    assert len(dropped_bundle.report.warnings) == 1

    # Policy 3: interpolate
    interp_bundle = load_imu_csv(csv_with_nan, missing_policy="interpolate")
    assert interp_bundle.report.valid_rows == 4
    assert pytest.approx(float(interp_bundle.df.loc[1, "ax"])) == 2.0
    assert pytest.approx(float(interp_bundle.df.loc[2, "gy"])) == 0.2


def test_corrupted_non_numeric_values(tmp_path: Path) -> None:
    """Verify non-numeric strings and infinities are detected and reported."""
    corrupted_csv = tmp_path / "corrupted.csv"
    corrupted_csv.write_text(
        "timestamp,ax,ay,az,gx,gy,gz\n"
        "0.00,1.0,2.0,9.8,0.1,0.2,0.3\n"
        "0.01,BAD_VAL,2.0,9.8,0.1,0.2,0.3\n"
        "0.02,3.0,inf,9.8,0.1,0.2,0.3\n"
        "0.03,4.0,2.0,9.8,0.1,0.2,0.3\n",
        encoding="utf-8",
    )

    with pytest.raises(DataLoaderError, match="non-numeric or non-finite"):
        load_imu_csv(corrupted_csv, missing_policy="raise")

    bundle = load_imu_csv(corrupted_csv, missing_policy="drop")
    assert bundle.report.invalid_numeric_count == 2
    assert bundle.report.valid_rows == 2


def test_timestamp_ordering_and_duplicates(tmp_path: Path) -> None:
    """Verify duplicate and non-monotonic timestamps under strict and non-strict modes."""
    unordered_csv = tmp_path / "unordered.csv"
    unordered_csv.write_text(
        "timestamp,ax,ay,az,gx,gy,gz\n"
        "0.00,1.0,0.0,9.8,0.0,0.0,0.0\n"
        "0.02,3.0,0.0,9.8,0.0,0.0,0.0\n"
        "0.01,2.0,0.0,9.8,0.0,0.0,0.0\n"
        "0.02,3.5,0.0,9.8,0.0,0.0,0.0\n"
        "0.03,4.0,0.0,9.8,0.0,0.0,0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(DataLoaderError, match="not strictly increasing"):
        load_imu_csv(unordered_csv, strict_monotonic=True)

    repaired = load_imu_csv(unordered_csv, strict_monotonic=False)
    assert repaired.report.is_timestamp_monotonic is False
    assert repaired.report.non_monotonic_violation_count >= 1
    assert repaired.report.valid_rows == 4  # duplicate 0.02 removed
    assert list(repaired.df["timestamp"]) == [0.00, 0.01, 0.02, 0.03]
    assert list(repaired.df["ax"]) == [1.0, 2.0, 3.0, 4.0]


def test_estimate_sampling_frequency_and_dropouts() -> None:
    """Verify sampling frequency estimation on uniform grids and with isolated dropouts."""
    # Exact 400 Hz grid
    t_400 = np.arange(0, 1000, dtype=np.float64) * 0.0025
    stats = estimate_sampling_frequency(t_400)
    assert pytest.approx(stats["estimated_rate_hz"], rel=1e-9) == 400.0
    assert pytest.approx(stats["mean_dt"], rel=1e-9) == 0.0025
    assert pytest.approx(stats["std_dt"], abs=1e-12) == 0.0

    # 200 Hz grid with 2 dropped samples
    t_200_dropout = np.delete(np.arange(0, 200, dtype=np.float64) * 0.005, [50, 120])
    stats_drop = estimate_sampling_frequency(t_200_dropout)
    # Median dt remains 0.005 s (200 Hz), while max_dt reflects the 0.010 s gap
    assert pytest.approx(stats_drop["estimated_rate_hz"], rel=1e-9) == 200.0
    assert pytest.approx(stats_drop["max_dt"], rel=1e-9) == 0.010

    with pytest.raises(DataLoaderError, match="At least 2 valid timestamps"):
        estimate_sampling_frequency(np.array([0.0]))

    with pytest.raises(DataLoaderError, match="do not advance"):
        estimate_sampling_frequency(np.array([1.0, 1.0, 1.0]))
