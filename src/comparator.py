"""
Multi-Dataset Batch Comparison module for VIO Data Analyzer.

Compares 2 or more IMU datasets (Standard CSV, EuRoC MAV, TUM-VI) side-by-side
across timing stability, sampling rate, jitter, noise densities, spectral
bandwidth, and Butterworth filtering performance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

from src.allan_variance import analyze_imu_allan_variance, export_kalibr_noise_params
from src.data_loader import load_imu_csv
from src.filtering import apply_butterworth_to_imu, compare_raw_and_filtered
from src.imu_analysis import analyze_imu_data
from src.spectral_analysis import analyze_imu_spectrum, recommend_butterworth_cutoff


def compare_datasets(
    dataset_paths: Iterable[str | Path],
    bw_cutoff_hz: float = 6.0,
    bw_order: int = 4,
) -> pd.DataFrame:
    """
    Analyze and compare multiple IMU datasets side-by-side.

    Returns a Pandas DataFrame with one row per dataset.
    """
    rows: list[dict[str, object]] = []
    for raw_path in dataset_paths:
        path = Path(raw_path)
        bundle = load_imu_csv(path, dataset_format="auto")
        df = bundle.df
        fs = bundle.report.estimated_sampling_rate_hz

        analysis = analyze_imu_data(df)
        spec = analyze_imu_spectrum(df, sampling_rate_hz=fs)
        rec_fc = recommend_butterworth_cutoff(spec, sampling_rate_hz=fs)
        adev = analyze_imu_allan_variance(df, sampling_rate_hz=fs)
        kalibr = export_kalibr_noise_params(adev)

        bw_df = apply_butterworth_to_imu(
            df,
            cutoff_hz=min(bw_cutoff_hz, 0.45 * fs),
            sampling_rate_hz=fs,
            order=bw_order,
            zero_phase=True,
        )
        bw_comp = compare_raw_and_filtered(df, bw_df)
        accel_noise_red = float(bw_comp.loc[["ax", "ay", "az"], "hf_noise_reduction_pct"].mean())
        gyro_noise_red = float(bw_comp.loc[["gx", "gy", "gz"], "hf_noise_reduction_pct"].mean())

        s = analysis.sampling
        rows.append(
            {
                "dataset": path.name,
                "format": bundle.report.detected_format,
                "samples": s.sample_count,
                "duration_s": round(s.duration_seconds, 3),
                "rate_hz": round(s.estimated_rate_hz, 3),
                "jitter_us": round(s.std_dt_seconds * 1e6, 3),
                "gaps": s.detected_gap_count,
                "gravity_norm": round(analysis.gravity_magnitude_estimate, 4),
                "rec_cutoff_hz": round(rec_fc, 2),
                "gyro_noise_density": kalibr["gyroscope_noise_density"],
                "accel_noise_density": kalibr["accelerometer_noise_density"],
                "bw_accel_noise_red_pct": round(accel_noise_red, 2),
                "bw_gyro_noise_red_pct": round(gyro_noise_red, 2),
            }
        )

    return pd.DataFrame(rows)
