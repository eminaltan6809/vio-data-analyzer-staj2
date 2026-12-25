"""
Pre-test Automated Sensor Health Check CLI (Phase 4, Day 24).

Verifies IMU sampling rate stability, missing packets/gaps, NaN/Inf integrity,
gyro/accel noise floor, and optional camera-IMU temporal alignment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

from src.camera_calibration import check_camera_imu_time_alignment
from src.data_loader import load_imu_csv
from src.imu_analysis import analyze_sampling_intervals
from src.visual_frontend import load_euroc_cam0_index


def run_sensor_health_check(
    imu_csv: str | Path,
    expected_hz: float = 200.0,
    rate_tolerance_hz: float = 5.0,
    max_gap_count: int = 5,
    max_gyro_noise_floor: float = 0.05,
    cam0_dir: str | Path | None = None,
    timeshift_s: float = 0.0,
) -> dict[str, object]:
    """Run automated pre-test sensor diagnostics and return structured health report."""
    df = load_imu_csv(imu_csv, missing_policy="drop").df
    sampling = analyze_sampling_intervals(df["timestamp"])

    has_nan = bool(df[["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]].isna().any().any())
    rate_ok = abs(sampling.estimated_rate_hz - expected_hz) <= rate_tolerance_hz
    gaps_ok = sampling.detected_gap_count <= max_gap_count

    # High-frequency noise floor proxy via first-difference std / sqrt(2)
    gyro_diff_std = float(np.mean(np.std(np.diff(df[["gx", "gy", "gz"]].to_numpy(), axis=0), axis=0)) / np.sqrt(2.0))
    accel_diff_std = float(np.mean(np.std(np.diff(df[["ax", "ay", "az"]].to_numpy(), axis=0), axis=0)) / np.sqrt(2.0))
    noise_ok = gyro_diff_std <= max_gyro_noise_floor

    cam_sync: dict[str, object] | None = None
    cam_ok = True
    if cam0_dir is not None:
        cam_idx = load_euroc_cam0_index(cam0_dir)
        cam_t = np.array([ts_ns * 1e-9 for ts_ns, _ in cam_idx], dtype=np.float64)
        imu_t = df["timestamp"].to_numpy(dtype=np.float64)
        cam_sync = check_camera_imu_time_alignment(cam_t, imu_t, timeshift_cam_imu_s=timeshift_s)
        cam_ok = bool(cam_sync["is_aligned"])

    overall_ok = (not has_nan) and rate_ok and gaps_ok and noise_ok and cam_ok

    return {
        "overall_healthy": overall_ok,
        "imu_samples": int(len(df)),
        "effective_rate_hz": float(sampling.estimated_rate_hz),
        "expected_rate_hz": float(expected_hz),
        "rate_ok": rate_ok,
        "gap_count": int(sampling.detected_gap_count),
        "gaps_ok": gaps_ok,
        "dt_std_ms": float(sampling.std_dt_seconds * 1e3),
        "has_nan": has_nan,
        "gyro_noise_floor_rad_s": gyro_diff_std,
        "accel_noise_floor_m_s2": accel_diff_std,
        "noise_ok": noise_ok,
        "camera_sync": cam_sync,
        "camera_sync_ok": cam_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-test Sensor Health Check CLI")
    parser.add_argument("--imu", required=True, help="Path to IMU CSV file")
    parser.add_argument("--expected-hz", type=float, default=200.0)
    parser.add_argument("--rate-tol", type=float, default=5.0)
    parser.add_argument("--max-gaps", type=int, default=5)
    parser.add_argument("--cam0", default=None, help="Optional EuRoC cam0 directory")
    parser.add_argument("--timeshift", type=float, default=0.0)
    args = parser.parse_args(argv)

    report = run_sensor_health_check(
        imu_csv=args.imu,
        expected_hz=args.expected_hz,
        rate_tolerance_hz=args.rate_tol,
        max_gap_count=args.max_gaps,
        cam0_dir=args.cam0,
        timeshift_s=args.timeshift,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["overall_healthy"] else 2


if __name__ == "__main__":
    sys.exit(main())
