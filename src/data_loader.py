"""
CSV Data Loader module for VIO Data Analyzer.

Provides robust loading, schema validation, timestamp verification, missing-data
detection, and sampling frequency estimation for IMU sensor datasets in both:
1. Standard VIO CSV format:
   ``timestamp,ax,ay,az,gx,gy,gz`` (timestamps in seconds, accel in m/s^2, gyro in rad/s)
2. EuRoC MAV IMU CSV format (ASL ETH Zurich dataset convention):
   ``#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

STANDARD_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
)

IMU_AXIS_COLUMNS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")

EUROC_COLUMN_MAP: dict[str, str] = {
    "#timestamp [ns]": "timestamp_ns",
    "timestamp [ns]": "timestamp_ns",
    "w_RS_S_x [rad s^-1]": "gx",
    "w_RS_S_y [rad s^-1]": "gy",
    "w_RS_S_z [rad s^-1]": "gz",
    "a_RS_S_x [m s^-2]": "ax",
    "a_RS_S_y [m s^-2]": "ay",
    "a_RS_S_z [m s^-2]": "az",
    # TUM-VI IMU CSV column aliases (nanosecond timestamps + rad/s + m/s^2)
    "w_x": "gx",
    "w_y": "gy",
    "w_z": "gz",
    "a_x": "ax",
    "a_y": "ay",
    "a_z": "az",
}


class DataLoaderError(ValueError):
    """Exception raised when an IMU CSV file is missing, malformed, or invalid."""


@dataclass(frozen=True)
class IMUDataValidationReport:
    """Summary of validation checks and timing metrics for a loaded IMU dataset."""

    file_path: str
    detected_format: Literal["standard", "euroc"]
    total_rows_raw: int
    valid_rows: int
    missing_value_count: int
    missing_by_column: dict[str, int]
    invalid_numeric_count: int
    is_timestamp_monotonic: bool
    duplicate_timestamp_count: int
    non_monotonic_violation_count: int
    duration_seconds: float
    estimated_sampling_rate_hz: float
    mean_dt_seconds: float
    median_dt_seconds: float
    std_dt_seconds: float
    min_dt_seconds: float
    max_dt_seconds: float
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class IMUDataBundle:
    """Container holding the validated IMU DataFrame and its validation report."""

    df: pd.DataFrame
    report: IMUDataValidationReport


def estimate_sampling_frequency(timestamps: np.ndarray | pd.Series) -> dict[str, float]:
    """
    Estimate IMU sampling frequency and interval statistics from timestamps in seconds.

    Uses the median sampling interval (dt) as the primary frequency estimator for
    robustness against isolated sample dropouts, while also reporting mean, standard
    deviation, minimum, and maximum dt.

    Parameters
    ----------
    timestamps : np.ndarray | pd.Series
        1D sequence of timestamps in seconds.

    Returns
    -------
    dict[str, float]
        Dictionary with keys: ``estimated_rate_hz``, ``mean_dt``, ``median_dt``,
        ``std_dt``, ``min_dt``, ``max_dt``, and ``duration``.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1 or ts.size < 2:
        raise DataLoaderError(
            "At least 2 valid timestamps are required to estimate sampling frequency."
        )

    if not np.all(np.isfinite(ts)):
        raise DataLoaderError("Timestamps contain NaN or infinite values.")

    dt = np.diff(ts)
    positive_dt = dt[dt > 0.0]
    if positive_dt.size == 0:
        raise DataLoaderError(
            "Timestamps do not advance in time (all time differences <= 0)."
        )

    median_dt = float(np.median(positive_dt))
    mean_dt = float(np.mean(positive_dt))
    std_dt = float(np.std(positive_dt, ddof=1)) if positive_dt.size > 1 else 0.0
    min_dt = float(np.min(dt))
    max_dt = float(np.max(dt))
    duration = float(ts[-1] - ts[0])
    estimated_rate_hz = float(1.0 / median_dt) if median_dt > 0.0 else 0.0

    return {
        "estimated_rate_hz": estimated_rate_hz,
        "mean_dt": mean_dt,
        "median_dt": median_dt,
        "std_dt": std_dt,
        "min_dt": min_dt,
        "max_dt": max_dt,
        "duration": duration,
    }


def _detect_and_normalize_columns(
    raw_df: pd.DataFrame,
    dataset_format: Literal["auto", "standard", "euroc"],
) -> tuple[pd.DataFrame, Literal["standard", "euroc"]]:
    """Normalize column names and detect whether the file is standard or EuRoC format."""
    stripped_cols = {col: str(col).strip() for col in raw_df.columns}
    df = raw_df.rename(columns=stripped_cols)
    col_set = set(df.columns)

    is_standard = set(STANDARD_COLUMNS).issubset(col_set)
    euroc_mapped = {
        col: EUROC_COLUMN_MAP[col] for col in df.columns if col in EUROC_COLUMN_MAP
    }
    mapped_targets = set(euroc_mapped.values())
    required_euroc_targets = {"timestamp_ns", "ax", "ay", "az", "gx", "gy", "gz"}
    is_euroc = required_euroc_targets.issubset(mapped_targets)

    if dataset_format == "standard":
        if not is_standard:
            missing = sorted(set(STANDARD_COLUMNS) - col_set)
            raise DataLoaderError(
                f"Missing required standard IMU columns: {missing}. "
                f"Found columns: {list(df.columns)}"
            )
        detected: Literal["standard", "euroc"] = "standard"
    elif dataset_format == "euroc":
        if not is_euroc:
            missing = sorted(required_euroc_targets - mapped_targets)
            raise DataLoaderError(
                f"Missing required EuRoC MAV IMU columns (mapped targets missing: {missing}). "
                f"Found columns: {list(df.columns)}"
            )
        detected = "euroc"
    elif dataset_format == "auto":
        if is_standard:
            detected = "standard"
        elif is_euroc:
            detected = "euroc"
        else:
            missing_std = sorted(set(STANDARD_COLUMNS) - col_set)
            raise DataLoaderError(
                f"Unrecognized IMU CSV schema. Missing standard columns {missing_std}. "
                f"Found columns: {list(df.columns)}"
            )
    else:
        raise DataLoaderError(
            f"Unsupported dataset_format '{dataset_format}'. Expected 'auto', 'standard', or 'euroc'."
        )

    if detected == "euroc":
        df = df.rename(columns=euroc_mapped)
        df = df[["timestamp_ns", "ax", "ay", "az", "gx", "gy", "gz"]].copy()
    else:
        df = df[list(STANDARD_COLUMNS)].copy()

    return df, detected


def load_imu_csv(
    file_path: str | Path,
    dataset_format: Literal["auto", "standard", "euroc"] = "auto",
    missing_policy: Literal["raise", "drop", "interpolate"] = "raise",
    strict_monotonic: bool = True,
    euroc_zero_start: bool = True,
) -> IMUDataBundle:
    """
    Load and validate a timestamped IMU CSV file.

    Parameters
    ----------
    file_path : str | Path
        Path to the input CSV file.
    dataset_format : {"auto", "standard", "euroc"}, default "auto"
        Schema format. ``"auto"`` detects standard ``timestamp,ax,ay,az,gx,gy,gz``
        or EuRoC MAV ``#timestamp [ns],w_RS_S_x [rad s^-1],...`` headers.
    missing_policy : {"raise", "drop", "interpolate"}, default "raise"
        How to handle missing or non-numeric cells in sensor axes:
        - ``"raise"``: Raise ``DataLoaderError`` if any missing/invalid values exist.
        - ``"drop"``: Drop rows containing missing/invalid values (if >= 2 rows remain).
        - ``"interpolate"``: Linearly interpolate missing sensor axis values over time.
    strict_monotonic : bool, default True
        If ``True``, raises ``DataLoaderError`` when timestamps contain duplicates
        or decrease in time. If ``False``, sorts by timestamp, drops duplicate
        timestamps, and appends a warning to the validation report.
    euroc_zero_start : bool, default True
        For EuRoC MAV datasets (19-digit nanosecond epoch timestamps), subtract the
        initial timestamp in 64-bit integer arithmetic before converting to float64
        seconds so sub-microsecond precision is not lost to IEEE-754 53-bit mantissa
        rounding.

    Returns
    -------
    IMUDataBundle
        Validated DataFrame (columns: ``timestamp, ax, ay, az, gx, gy, gz``) and
        ``IMUDataValidationReport``.
    """
    path = Path(file_path)
    if not path.exists():
        raise DataLoaderError(f"IMU CSV file not found: {path}")
    if not path.is_file():
        raise DataLoaderError(f"Path is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise DataLoaderError(f"IMU CSV file is empty (0 bytes): {path}")

    if missing_policy not in ("raise", "drop", "interpolate"):
        raise DataLoaderError(
            f"Invalid missing_policy '{missing_policy}'. Choose 'raise', 'drop', or 'interpolate'."
        )

    try:
        raw_df = pd.read_csv(path, dtype=str, keep_default_na=True)
    except Exception as exc:
        raise DataLoaderError(f"Failed to parse CSV file '{path}': {exc}") from exc

    if raw_df.empty or len(raw_df) == 0:
        raise DataLoaderError(f"IMU CSV file '{path}' contains no data rows.")

    df, detected_format = _detect_and_normalize_columns(raw_df, dataset_format)
    total_rows_raw = len(df)
    ts_col = "timestamp_ns" if detected_format == "euroc" else "timestamp"
    working_cols = [ts_col, *IMU_AXIS_COLUMNS]

    warnings_list: list[str] = []
    missing_by_col: dict[str, int] = {}
    invalid_numeric_count = 0

    numeric_df = pd.DataFrame(index=df.index)
    for col in working_cols:
        raw_series = df[col]
        is_blank = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
        coerced = pd.to_numeric(raw_series, errors="coerce")
        is_non_numeric = (~is_blank) & coerced.isna()
        is_non_finite = coerced.notna() & (~np.isfinite(coerced))

        invalid_count_col = int(is_non_numeric.sum() + is_non_finite.sum())
        invalid_numeric_count += invalid_count_col
        if invalid_count_col > 0:
            coerced = coerced.where(np.isfinite(coerced), np.nan)

        canonical_name = "timestamp" if col == ts_col else col
        missing_by_col[canonical_name] = int(is_blank.sum() + invalid_count_col)
        numeric_df[col] = coerced

    total_missing = int(sum(missing_by_col.values()))

    if invalid_numeric_count > 0 and missing_policy == "raise":
        raise DataLoaderError(
            f"Found {invalid_numeric_count} non-numeric or non-finite value(s) in '{path}'. "
            f"Missing/invalid breakdown by column: {missing_by_col}"
        )

    if total_missing > 0:
        if missing_policy == "raise":
            raise DataLoaderError(
                f"Found {total_missing} missing value(s) in '{path}': {missing_by_col}"
            )
        elif missing_policy == "drop":
            before_len = len(numeric_df)
            numeric_df = numeric_df.dropna(subset=working_cols).reset_index(drop=True)
            dropped = before_len - len(numeric_df)
            warnings_list.append(
                f"Dropped {dropped} row(s) containing missing or invalid values."
            )
        elif missing_policy == "interpolate":
            if numeric_df[ts_col].isna().any():
                before_len = len(numeric_df)
                numeric_df = numeric_df.dropna(subset=[ts_col]).reset_index(drop=True)
                warnings_list.append(
                    f"Dropped {before_len - len(numeric_df)} row(s) with missing timestamps before interpolation."
                )
            numeric_df[list(IMU_AXIS_COLUMNS)] = (
                numeric_df[list(IMU_AXIS_COLUMNS)]
                .interpolate(method="linear", limit_direction="both")
            )
            if numeric_df[list(IMU_AXIS_COLUMNS)].isna().any().any():
                raise DataLoaderError(
                    f"Unable to interpolate all missing sensor values in '{path}'."
                )
            warnings_list.append(
                f"Linearly interpolated {total_missing} missing/invalid value(s)."
            )

    if len(numeric_df) < 2:
        raise DataLoaderError(
            f"Insufficient valid IMU rows ({len(numeric_df)}) in '{path}'; at least 2 are required."
        )

    if detected_format == "euroc":
        ts_ns_int = np.round(numeric_df["timestamp_ns"].to_numpy(dtype=np.float64)).astype(np.int64)
        # Re-parse integer strings directly when possible to preserve exact 64-bit integer precision
        try:
            raw_valid_ts = df.loc[numeric_df.index, "timestamp_ns"].astype(str).str.strip()
            ts_ns_int = np.array([int(float(v)) if "." in v else int(v) for v in raw_valid_ts], dtype=np.int64)
        except (ValueError, OverflowError):
            pass
        if euroc_zero_start:
            numeric_df["timestamp"] = (ts_ns_int - ts_ns_int[0]).astype(np.float64) * 1e-9
        else:
            numeric_df["timestamp"] = ts_ns_int.astype(np.float64) * 1e-9
    else:
        numeric_df["timestamp"] = numeric_df["timestamp"].astype(np.float64)

    ts_values = numeric_df["timestamp"].to_numpy(dtype=np.float64)
    dt_raw = np.diff(ts_values)
    duplicate_count = int(np.sum(dt_raw == 0.0))
    decreasing_count = int(np.sum(dt_raw < 0.0))
    non_monotonic_violations = duplicate_count + decreasing_count
    is_monotonic = non_monotonic_violations == 0

    if not is_monotonic:
        if strict_monotonic:
            raise DataLoaderError(
                f"Timestamps in '{path}' are not strictly increasing: "
                f"{duplicate_count} duplicate(s) and {decreasing_count} decreasing step(s) detected."
            )
        numeric_df = (
            numeric_df.sort_values(by="timestamp", kind="mergesort")
            .drop_duplicates(subset=["timestamp"], keep="first")
            .reset_index(drop=True)
        )
        warnings_list.append(
            f"Sorted timestamps and removed {duplicate_count} duplicate timestamp(s)."
        )

    if len(numeric_df) < 2:
        raise DataLoaderError(
            f"Insufficient unique timestamp rows ({len(numeric_df)}) in '{path}'."
        )

    canonical_df = numeric_df[list(STANDARD_COLUMNS)].copy()
    for col in STANDARD_COLUMNS:
        canonical_df[col] = canonical_df[col].astype(np.float64)

    freq_stats = estimate_sampling_frequency(canonical_df["timestamp"].to_numpy())

    report = IMUDataValidationReport(
        file_path=str(path),
        detected_format=detected_format,
        total_rows_raw=total_rows_raw,
        valid_rows=len(canonical_df),
        missing_value_count=total_missing,
        missing_by_column=missing_by_col,
        invalid_numeric_count=invalid_numeric_count,
        is_timestamp_monotonic=is_monotonic,
        duplicate_timestamp_count=duplicate_count,
        non_monotonic_violation_count=non_monotonic_violations,
        duration_seconds=freq_stats["duration"],
        estimated_sampling_rate_hz=freq_stats["estimated_rate_hz"],
        mean_dt_seconds=freq_stats["mean_dt"],
        median_dt_seconds=freq_stats["median_dt"],
        std_dt_seconds=freq_stats["std_dt"],
        min_dt_seconds=freq_stats["min_dt"],
        max_dt_seconds=freq_stats["max_dt"],
        warnings=warnings_list,
    )

    return IMUDataBundle(df=canonical_df, report=report)


def generate_synthetic_imu_dataset(
    duration_seconds: float = 10.0,
    sampling_rate_hz: float = 200.0,
    seed: int = 42,
    include_timestamp_jitter: bool = True,
) -> pd.DataFrame:
    """
    Generate a deterministic SYNTHETIC 6-axis IMU dataset for development and testing.

    NOTE: This data is purely synthetic and mathematically simulated. It must never
    be represented as real-world physical IMU recordings.

    Signal model:
    - Sampling rate: ``sampling_rate_hz`` (default 200 Hz, matching typical VIO IMUs).
    - Accelerometer (m/s^2):
      - ``ax``: 0.8 * sin(2*pi*0.5*t) + 0.25 * cos(2*pi*1.8*t) + bias + white noise
      - ``ay``: 0.6 * cos(2*pi*0.4*t) + 0.20 * sin(2*pi*2.2*t) + bias + white noise
      - ``az``: 9.80665 (gravity) + 0.4 * sin(2*pi*1.0*t) + bias + white noise
    - Gyroscope (rad/s):
      - ``gx``: 0.35 * sin(2*pi*0.6*t) + bias + white noise
      - ``gy``: 0.25 * cos(2*pi*0.5*t) + bias + white noise
      - ``gz``: 0.50 * sin(2*pi*0.3*t) + bias + white noise

    Parameters
    ----------
    duration_seconds : float, default 10.0
        Total duration of synthetic trajectory in seconds.
    sampling_rate_hz : float, default 200.0
        Nominal IMU sampling frequency in Hz.
    seed : int, default 42
        Random number generator seed for reproducibility.
    include_timestamp_jitter : bool, default True
        Whether to add realistic microsecond-scale clock jitter (std = 20 us).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``timestamp, ax, ay, az, gx, gy, gz``.
    """
    if duration_seconds <= 0.0 or sampling_rate_hz <= 0.0:
        raise ValueError("duration_seconds and sampling_rate_hz must be positive.")

    rng = np.random.default_rng(seed=seed)
    n_samples = int(round(duration_seconds * sampling_rate_hz)) + 1
    dt = 1.0 / sampling_rate_hz
    t = np.arange(n_samples, dtype=np.float64) * dt

    if include_timestamp_jitter and n_samples > 2:
        jitter = rng.normal(loc=0.0, scale=2.0e-5, size=n_samples)
        jitter[0] = 0.0
        t_jittered = t + jitter
        # Ensure strictly increasing timestamps
        t = np.maximum.accumulate(t_jittered + np.arange(n_samples) * 1e-12)

    # Accelerometer signals (m/s^2) with bias and Gaussian white noise
    accel_noise_std = 0.08
    ax = (
        0.80 * np.sin(2.0 * np.pi * 0.5 * t)
        + 0.25 * np.cos(2.0 * np.pi * 1.8 * t)
        + 0.03
        + rng.normal(0.0, accel_noise_std, size=n_samples)
    )
    ay = (
        0.60 * np.cos(2.0 * np.pi * 0.4 * t)
        + 0.20 * np.sin(2.0 * np.pi * 2.2 * t)
        - 0.02
        + rng.normal(0.0, accel_noise_std, size=n_samples)
    )
    az = (
        9.80665
        + 0.40 * np.sin(2.0 * np.pi * 1.0 * t)
        + 0.04
        + rng.normal(0.0, accel_noise_std, size=n_samples)
    )

    # Gyroscope signals (rad/s) with bias and Gaussian white noise
    gyro_noise_std = 0.015
    gx = (
        0.35 * np.sin(2.0 * np.pi * 0.6 * t)
        + 0.005
        + rng.normal(0.0, gyro_noise_std, size=n_samples)
    )
    gy = (
        0.25 * np.cos(2.0 * np.pi * 0.5 * t)
        - 0.004
        + rng.normal(0.0, gyro_noise_std, size=n_samples)
    )
    gz = (
        0.50 * np.sin(2.0 * np.pi * 0.3 * t)
        + 0.003
        + rng.normal(0.0, gyro_noise_std, size=n_samples)
    )

    return pd.DataFrame(
        {
            "timestamp": np.round(t, 9),
            "ax": np.round(ax, 6),
            "ay": np.round(ay, 6),
            "az": np.round(az, 6),
            "gx": np.round(gx, 6),
            "gy": np.round(gy, 6),
            "gz": np.round(gz, 6),
        }
    )


def save_synthetic_sample_files(samples_dir: str | Path) -> dict[str, Path]:
    """
    Generate and save synthetic IMU datasets in both Standard and EuRoC MAV formats.

    Parameters
    ----------
    samples_dir : str | Path
        Directory where synthetic CSV files will be written.

    Returns
    -------
    dict[str, Path]
        Paths to ``standard_csv`` and ``euroc_csv``.
    """
    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_std = generate_synthetic_imu_dataset(
        duration_seconds=10.0,
        sampling_rate_hz=200.0,
        seed=42,
        include_timestamp_jitter=True,
    )
    std_path = out_dir / "synthetic_imu.csv"
    df_std.to_csv(std_path, index=False)

    # Create synthetic EuRoC MAV format dataset (timestamps in integer ns, gyro then accel)
    base_epoch_ns = 1_403_636_580_000_000_000
    ts_ns = base_epoch_ns + np.round(df_std["timestamp"].to_numpy() * 1e9).astype(np.int64)
    df_euroc = pd.DataFrame(
        {
            "#timestamp [ns]": ts_ns,
            "w_RS_S_x [rad s^-1]": df_std["gx"],
            "w_RS_S_y [rad s^-1]": df_std["gy"],
            "w_RS_S_z [rad s^-1]": df_std["gz"],
            "a_RS_S_x [m s^-2]": df_std["ax"],
            "a_RS_S_y [m s^-2]": df_std["ay"],
            "a_RS_S_z [m s^-2]": df_std["az"],
        }
    )
    euroc_path = out_dir / "synthetic_euroc_imu.csv"
    df_euroc.to_csv(euroc_path, index=False)

    return {"standard_csv": std_path, "euroc_csv": euroc_path}


def load_imu_jsonl(file_path: str | Path) -> pd.DataFrame:
    """
    Load 6-axis IMU measurements from a JSON Lines (``.jsonl``) telemetry log.

    Supports both flat records ``{"timestamp": ..., "ax": ..., ...}`` and nested
    PlotJuggler-style records ``{"timestamp": ..., "imu": {"ax": ..., ...}}``.
    """
    import json

    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DataLoaderError(f"JSONL telemetry file not found: {path}")

    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataLoaderError(f"Invalid JSON at line {line_no} in '{path}': {exc}") from exc

            src_imu = obj.get("imu", obj) if isinstance(obj, dict) else None
            if not isinstance(src_imu, dict) or "timestamp" not in obj:
                raise DataLoaderError(f"Missing 'timestamp' or IMU fields at line {line_no} in '{path}'.")
            try:
                rec = {"timestamp": float(obj["timestamp"])}
                for col in IMU_AXIS_COLUMNS:
                    rec[col] = float(src_imu[col])
            except (KeyError, TypeError, ValueError) as exc:
                raise DataLoaderError(f"Missing or non-numeric IMU axis at line {line_no} in '{path}': {exc}") from exc
            rows.append(rec)

    if len(rows) < 2:
        raise DataLoaderError(f"Insufficient valid rows ({len(rows)}) in JSONL file '{path}'.")

    return pd.DataFrame(rows, columns=list(STANDARD_COLUMNS))
