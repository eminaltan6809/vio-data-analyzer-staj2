"""
Visualization module for VIO Data Analyzer.

Generates publication- and engineering-grade Matplotlib diagnostic figures:
1. Accelerometer 3-axis time-series plots (m/s^2 vs. s)
2. Gyroscope 3-axis time-series plots (rad/s vs. s)
3. Sampling interval (dt) time-series and distribution plots (ms)
4. Statistical distributions (histograms with mean/std markers per IMU axis)
5. Raw vs. filtered signal comparison plots (Moving Average & Butterworth)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_accelerometer_timeseries(
    df: pd.DataFrame,
    output_path: str | Path,
    title: str = "IMU Accelerometer Time-Series Measurements (ax, ay, az)",
) -> Path:
    """
    Generate and save a 3-panel accelerometer time-series figure.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``timestamp, ax, ay, az``.
    output_path : str | Path
        Destination file path (e.g., ``plots/accelerometer_timeseries.png``).
    title : str
        Figure suptitle.

    Returns
    -------
    Path
        Resolved path to the saved PNG figure.
    """
    out = _prepare_output_path(output_path)
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t - t[0]

    axes_info = [
        ("ax", "Accel X (ax)", "#1f77b4"),
        ("ay", "Accel Y (ay)", "#ff7f0e"),
        ("az", "Accel Z (az)", "#2ca02c"),
    ]

    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax_plot, (col, label, color) in zip(axs, axes_info):
        series = df[col].to_numpy(dtype=np.float64)
        mean_val = float(np.mean(series))
        ax_plot.plot(
            t_rel,
            series,
            color=color,
            linewidth=0.9,
            alpha=0.85,
            label=f"{label} [m/s²]",
        )
        ax_plot.axhline(
            mean_val,
            color="#333333",
            linestyle="--",
            linewidth=1.0,
            label=f"Mean = {mean_val:.3f} m/s²",
        )
        ax_plot.set_ylabel(f"{col} [m/s²]", fontsize=10)
        ax_plot.grid(True, linestyle=":", alpha=0.6)
        ax_plot.legend(loc="upper right", fontsize=9)

    axs[-1].set_xlabel("Elapsed Time [s]", fontsize=10)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_imu_psd(
    spectrum_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Power Spectral Density (Welch PSD) — Accelerometer & Gyroscope",
) -> Path:
    """Plot log-scale Welch PSD for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = spectrum_results[col]
        ax_acc.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_acc.set_ylabel("Accel PSD [(m/s²)²/Hz]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="upper right", fontsize=9)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = spectrum_results[col]
        ax_gyr.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_gyr.set_xlabel("Frequency [Hz]", fontsize=10)
    ax_gyr.set_ylabel("Gyro PSD [(rad/s)²/Hz]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_allan_deviation(
    adev_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Overlapping Allan Deviation (ADEV) Noise Characterization",
) -> Path:
    """Plot log-log Allan Deviation curves for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = adev_results[col]
        ax_acc.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.4f})",  # type: ignore[attr-defined]
        )
    ax_acc.set_title("Accelerometer Allan Deviation", fontsize=11)
    ax_acc.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_acc.set_ylabel("σ(τ) [m/s²]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="best", fontsize=8.5)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = adev_results[col]
        ax_gyr.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.5f})",  # type: ignore[attr-defined]
        )
    ax_gyr.set_title("Gyroscope Allan Deviation", fontsize=11)
    ax_gyr.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_gyr.set_ylabel("σ(τ) [rad/s]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="best", fontsize=8.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_attitude_and_drift(
    comp_result: object,
    eskf_result: object,
    strapdown_result: object,
    output_path: str | Path,
    title: str = "Attitude Estimation (Complementary vs. ESKF) & Strapdown Dead-Reckoning Drift",
) -> Path:
    """Plot Roll/Pitch estimates alongside pure IMU strapdown position drift."""
    out = _prepare_output_path(output_path)
    t_rel = eskf_result.timestamps - eskf_result.timestamps[0]  # type: ignore[attr-defined]

    fig, axs = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axs[0].plot(t_rel, comp_result.roll_deg, color="#ff7f0e", linewidth=1.1, label="Complementary Roll [deg]")  # type: ignore[attr-defined]
    axs[0].plot(t_rel, eskf_result.roll_deg, color="#1f77b4", linestyle="--", linewidth=1.2, label="ESKF Roll [deg]")  # type: ignore[attr-defined]
    axs[0].set_ylabel("Roll [deg]", fontsize=10)
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="upper right", fontsize=9)

    axs[1].plot(t_rel, comp_result.pitch_deg, color="#2ca02c", linewidth=1.1, label="Complementary Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].plot(t_rel, eskf_result.pitch_deg, color="#d62728", linestyle="--", linewidth=1.2, label="ESKF Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].set_ylabel("Pitch [deg]", fontsize=10)
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="upper right", fontsize=9)

    drift_norm = np.linalg.norm(strapdown_result.positions, axis=1)  # type: ignore[attr-defined]
    axs[2].plot(t_rel, drift_norm, color="#9467bd", linewidth=1.3, label=f"Strapdown |Δp| (final={drift_norm[-1]:.1f} m)")
    axs[2].set_xlabel("Elapsed Time [s]", fontsize=10)
    axs[2].set_ylabel("Position Drift [m]", fontsize=10)
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gyroscope_timeseries(
    df: pd.DataFrame,
    output_path: str | Path,
    title: str = "IMU Gyroscope Time-Series Measurements (gx, gy, gz)",
) -> Path:
    """
    Generate and save a 3-panel gyroscope time-series figure.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``timestamp, gx, gy, gz``.
    output_path : str | Path
        Destination file path (e.g., ``plots/gyroscope_timeseries.png``).
    title : str
        Figure suptitle.

    Returns
    -------
    Path
        Resolved path to the saved PNG figure.
    """
    out = _prepare_output_path(output_path)
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t - t[0]

    axes_info = [
        ("gx", "Gyro X (gx)", "#d62728"),
        ("gy", "Gyro Y (gy)", "#9467bd"),
        ("gz", "Gyro Z (gz)", "#8c564b"),
    ]

    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax_plot, (col, label, color) in zip(axs, axes_info):
        series = df[col].to_numpy(dtype=np.float64)
        mean_val = float(np.mean(series))
        ax_plot.plot(
            t_rel,
            series,
            color=color,
            linewidth=0.9,
            alpha=0.85,
            label=f"{label} [rad/s]",
        )
        ax_plot.axhline(
            mean_val,
            color="#333333",
            linestyle="--",
            linewidth=1.0,
            label=f"Mean = {mean_val:.4f} rad/s",
        )
        ax_plot.set_ylabel(f"{col} [rad/s]", fontsize=10)
        ax_plot.grid(True, linestyle=":", alpha=0.6)
        ax_plot.legend(loc="upper right", fontsize=9)

    axs[-1].set_xlabel("Elapsed Time [s]", fontsize=10)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_imu_psd(
    spectrum_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Power Spectral Density (Welch PSD) — Accelerometer & Gyroscope",
) -> Path:
    """Plot log-scale Welch PSD for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = spectrum_results[col]
        ax_acc.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_acc.set_ylabel("Accel PSD [(m/s²)²/Hz]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="upper right", fontsize=9)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = spectrum_results[col]
        ax_gyr.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_gyr.set_xlabel("Frequency [Hz]", fontsize=10)
    ax_gyr.set_ylabel("Gyro PSD [(rad/s)²/Hz]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_allan_deviation(
    adev_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Overlapping Allan Deviation (ADEV) Noise Characterization",
) -> Path:
    """Plot log-log Allan Deviation curves for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = adev_results[col]
        ax_acc.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.4f})",  # type: ignore[attr-defined]
        )
    ax_acc.set_title("Accelerometer Allan Deviation", fontsize=11)
    ax_acc.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_acc.set_ylabel("σ(τ) [m/s²]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="best", fontsize=8.5)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = adev_results[col]
        ax_gyr.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.5f})",  # type: ignore[attr-defined]
        )
    ax_gyr.set_title("Gyroscope Allan Deviation", fontsize=11)
    ax_gyr.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_gyr.set_ylabel("σ(τ) [rad/s]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="best", fontsize=8.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_attitude_and_drift(
    comp_result: object,
    eskf_result: object,
    strapdown_result: object,
    output_path: str | Path,
    title: str = "Attitude Estimation (Complementary vs. ESKF) & Strapdown Dead-Reckoning Drift",
) -> Path:
    """Plot Roll/Pitch estimates alongside pure IMU strapdown position drift."""
    out = _prepare_output_path(output_path)
    t_rel = eskf_result.timestamps - eskf_result.timestamps[0]  # type: ignore[attr-defined]

    fig, axs = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axs[0].plot(t_rel, comp_result.roll_deg, color="#ff7f0e", linewidth=1.1, label="Complementary Roll [deg]")  # type: ignore[attr-defined]
    axs[0].plot(t_rel, eskf_result.roll_deg, color="#1f77b4", linestyle="--", linewidth=1.2, label="ESKF Roll [deg]")  # type: ignore[attr-defined]
    axs[0].set_ylabel("Roll [deg]", fontsize=10)
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="upper right", fontsize=9)

    axs[1].plot(t_rel, comp_result.pitch_deg, color="#2ca02c", linewidth=1.1, label="Complementary Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].plot(t_rel, eskf_result.pitch_deg, color="#d62728", linestyle="--", linewidth=1.2, label="ESKF Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].set_ylabel("Pitch [deg]", fontsize=10)
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="upper right", fontsize=9)

    drift_norm = np.linalg.norm(strapdown_result.positions, axis=1)  # type: ignore[attr-defined]
    axs[2].plot(t_rel, drift_norm, color="#9467bd", linewidth=1.3, label=f"Strapdown |Δp| (final={drift_norm[-1]:.1f} m)")
    axs[2].set_xlabel("Elapsed Time [s]", fontsize=10)
    axs[2].set_ylabel("Position Drift [m]", fontsize=10)
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sampling_intervals(
    df: pd.DataFrame,
    output_path: str | Path,
    gap_threshold_factor: float = 1.5,
    title: str = "IMU Sampling Interval (Δt) Stability & Jitter Inspection",
) -> Path:
    """
    Generate and save a 2-panel sampling interval time-series and histogram plot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing ``timestamp`` in seconds.
    output_path : str | Path
        Destination file path (e.g., ``plots/sampling_intervals.png``).
    gap_threshold_factor : float, default 1.5
        Multiplier of median dt used to illustrate the dropout detection threshold.
    title : str
        Figure suptitle.

    Returns
    -------
    Path
        Resolved path to the saved PNG figure.
    """
    out = _prepare_output_path(output_path)
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t[1:] - t[0]
    dt_ms = np.diff(t) * 1e3
    median_dt_ms = float(np.median(dt_ms))
    mean_dt_ms = float(np.mean(dt_ms))
    std_dt_us = float(np.std(dt_ms, ddof=1) * 1e3) if dt_ms.size > 1 else 0.0
    est_rate = 1000.0 / median_dt_ms if median_dt_ms > 0 else 0.0

    fig, (ax_ts, ax_hist) = plt.subplots(2, 1, figsize=(11, 7.0))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax_ts.plot(
        t_rel,
        dt_ms,
        color="#1f77b4",
        linewidth=0.8,
        alpha=0.85,
        label="Sample Interval Δt [ms]",
    )
    ax_ts.axhline(
        median_dt_ms,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"Median Δt = {median_dt_ms:.4f} ms ({est_rate:.2f} Hz)",
    )
    ax_ts.axhline(
        median_dt_ms * gap_threshold_factor,
        color="#d62728",
        linestyle=":",
        linewidth=1.2,
        label=f"Gap Threshold ({gap_threshold_factor:.1f}× Median = {median_dt_ms * gap_threshold_factor:.4f} ms)",
    )
    ax_ts.set_title("Sampling Interval Δt vs. Elapsed Time", fontsize=11)
    ax_ts.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax_ts.set_ylabel("Sampling Interval Δt [ms]", fontsize=10)
    ax_ts.grid(True, linestyle=":", alpha=0.6)
    ax_ts.legend(loc="upper right", fontsize=9)

    ax_hist.hist(
        dt_ms,
        bins=35,
        color="#4c72b0",
        edgecolor="white",
        alpha=0.85,
        label=f"Δt Distribution (σ = {std_dt_us:.2f} µs)",
    )
    ax_hist.axvline(
        mean_dt_ms,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.3,
        label=f"Mean Δt = {mean_dt_ms:.4f} ms",
    )
    ax_hist.set_title("Histogram of Sampling Intervals Δt", fontsize=11)
    ax_hist.set_xlabel("Sampling Interval Δt [ms]", fontsize=10)
    ax_hist.set_ylabel("Sample Count [count]", fontsize=10)
    ax_hist.grid(True, linestyle=":", alpha=0.6)
    ax_hist.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_statistical_distributions(
    df: pd.DataFrame,
    output_path: str | Path,
    title: str = "IMU Sensor Measurement Statistical Distributions (Accelerometer & Gyroscope)",
) -> Path:
    """
    Generate and save a 2x3 grid of histograms with mean and +/-1 std indicators.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``ax, ay, az, gx, gy, gz``.
    output_path : str | Path
        Destination file path (e.g., ``plots/imu_statistical_distributions.png``).
    title : str
        Figure suptitle.

    Returns
    -------
    Path
        Resolved path to the saved PNG figure.
    """
    out = _prepare_output_path(output_path)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    configs = [
        (axs[0, 0], "ax", "m/s²", "#1f77b4"),
        (axs[0, 1], "ay", "m/s²", "#ff7f0e"),
        (axs[0, 2], "az", "m/s²", "#2ca02c"),
        (axs[1, 0], "gx", "rad/s", "#d62728"),
        (axs[1, 1], "gy", "rad/s", "#9467bd"),
        (axs[1, 2], "gz", "rad/s", "#8c564b"),
    ]

    for ax_plot, col, unit, color in configs:
        vals = df[col].to_numpy(dtype=np.float64)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1))

        ax_plot.hist(
            vals,
            bins=32,
            color=color,
            edgecolor="white",
            alpha=0.80,
            label=f"{col} samples",
        )
        ax_plot.axvline(
            mean_v,
            color="#111111",
            linestyle="--",
            linewidth=1.2,
            label=f"μ = {mean_v:.3f} {unit}",
        )
        ax_plot.axvline(
            mean_v - std_v,
            color="#555555",
            linestyle=":",
            linewidth=1.0,
            label=f"±1σ = {std_v:.3f} {unit}",
        )
        ax_plot.axvline(mean_v + std_v, color="#555555", linestyle=":", linewidth=1.0)
        ax_plot.set_title(f"Distribution of {col} [{unit}]", fontsize=10.5)
        ax_plot.set_xlabel(f"{col} [{unit}]", fontsize=9.5)
        ax_plot.set_ylabel("Frequency [count]", fontsize=9.5)
        ax_plot.grid(True, linestyle=":", alpha=0.5)
        ax_plot.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_raw_vs_filtered_comparison(
    raw_df: pd.DataFrame,
    filtered_dfs: dict[str, pd.DataFrame],
    sensor_group: str,
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """
    Generate and save a 3-panel comparison of raw vs. filtered IMU signals.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Unfiltered IMU DataFrame containing ``timestamp`` and sensor axes.
    filtered_dfs : dict[str, pd.DataFrame]
        Mapping from filter label (e.g. ``"Moving Average (w=11)"`` or
        ``"Butterworth LPF (fc=5 Hz)"``) to filtered DataFrame.
    sensor_group : {"accelerometer", "gyroscope"}
        Which 3-axis group to plot.
    output_path : str | Path
        Destination file path.
    title : str | None, default None
        Optional custom suptitle.

    Returns
    -------
    Path
        Resolved path to the saved PNG figure.
    """
    out = _prepare_output_path(output_path)
    if sensor_group == "accelerometer":
        cols = ("ax", "ay", "az")
        unit = "m/s²"
        default_title = "Raw vs. Filtered Accelerometer Signals (ax, ay, az)"
    elif sensor_group == "gyroscope":
        cols = ("gx", "gy", "gz")
        unit = "rad/s"
        default_title = "Raw vs. Filtered Gyroscope Signals (gx, gy, gz)"
    else:
        raise ValueError("sensor_group must be 'accelerometer' or 'gyroscope'.")

    fig_title = title or default_title
    t = raw_df["timestamp"].to_numpy(dtype=np.float64)
    t_rel = t - t[0]

    palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    linestyles = ["-", "--", "-.", ":"]

    fig, axs = plt.subplots(3, 1, figsize=(11.5, 8.0), sharex=True)
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")

    for ax_plot, col in zip(axs, cols):
        raw_vals = raw_df[col].to_numpy(dtype=np.float64)
        ax_plot.plot(
            t_rel,
            raw_vals,
            color="#aaaaaa",
            linewidth=0.75,
            alpha=0.75,
            label=f"Raw {col} [{unit}]",
        )
        for idx, (filt_label, f_df) in enumerate(filtered_dfs.items()):
            f_vals = f_df[col].to_numpy(dtype=np.float64)
            ax_plot.plot(
                t_rel,
                f_vals,
                color=palette[idx % len(palette)],
                linestyle=linestyles[idx % len(linestyles)],
                linewidth=1.35,
                label=f"{filt_label}",
            )
        ax_plot.set_ylabel(f"{col} [{unit}]", fontsize=10)
        ax_plot.grid(True, linestyle=":", alpha=0.6)
        ax_plot.legend(loc="upper right", fontsize=9)

    axs[-1].set_xlabel("Elapsed Time [s]", fontsize=10)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_imu_psd(
    spectrum_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Power Spectral Density (Welch PSD) — Accelerometer & Gyroscope",
) -> Path:
    """Plot log-scale Welch PSD for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = spectrum_results[col]
        ax_acc.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_acc.set_ylabel("Accel PSD [(m/s²)²/Hz]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="upper right", fontsize=9)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = spectrum_results[col]
        ax_gyr.semilogy(
            res.frequencies_hz,  # type: ignore[attr-defined]
            res.psd,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.2,
            label=f"{col} (BW95={res.bandwidth_95_hz:.1f} Hz)",  # type: ignore[attr-defined]
        )
    ax_gyr.set_xlabel("Frequency [Hz]", fontsize=10)
    ax_gyr.set_ylabel("Gyro PSD [(rad/s)²/Hz]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_allan_deviation(
    adev_results: dict[str, object],
    output_path: str | Path,
    title: str = "IMU Overlapping Allan Deviation (ADEV) Noise Characterization",
) -> Path:
    """Plot log-log Allan Deviation curves for accelerometer and gyroscope axes."""
    out = _prepare_output_path(output_path)
    fig, (ax_acc, ax_gyr) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, color in (("ax", "#1f77b4"), ("ay", "#ff7f0e"), ("az", "#2ca02c")):
        res = adev_results[col]
        ax_acc.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.4f})",  # type: ignore[attr-defined]
        )
    ax_acc.set_title("Accelerometer Allan Deviation", fontsize=11)
    ax_acc.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_acc.set_ylabel("σ(τ) [m/s²]", fontsize=10)
    ax_acc.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_acc.legend(loc="best", fontsize=8.5)

    for col, color in (("gx", "#d62728"), ("gy", "#9467bd"), ("gz", "#8c564b")):
        res = adev_results[col]
        ax_gyr.loglog(
            res.taus_s,  # type: ignore[attr-defined]
            res.adev,  # type: ignore[attr-defined]
            color=color,
            linewidth=1.4,
            label=f"{col} (N={res.white_noise_n:.5f})",  # type: ignore[attr-defined]
        )
    ax_gyr.set_title("Gyroscope Allan Deviation", fontsize=11)
    ax_gyr.set_xlabel("Averaging Time τ [s]", fontsize=10)
    ax_gyr.set_ylabel("σ(τ) [rad/s]", fontsize=10)
    ax_gyr.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_gyr.legend(loc="best", fontsize=8.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_attitude_and_drift(
    comp_result: object,
    eskf_result: object,
    strapdown_result: object,
    output_path: str | Path,
    title: str = "Attitude Estimation (Complementary vs. ESKF) & Strapdown Dead-Reckoning Drift",
) -> Path:
    """Plot Roll/Pitch estimates alongside pure IMU strapdown position drift."""
    out = _prepare_output_path(output_path)
    t_rel = eskf_result.timestamps - eskf_result.timestamps[0]  # type: ignore[attr-defined]

    fig, axs = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axs[0].plot(t_rel, comp_result.roll_deg, color="#ff7f0e", linewidth=1.1, label="Complementary Roll [deg]")  # type: ignore[attr-defined]
    axs[0].plot(t_rel, eskf_result.roll_deg, color="#1f77b4", linestyle="--", linewidth=1.2, label="ESKF Roll [deg]")  # type: ignore[attr-defined]
    axs[0].set_ylabel("Roll [deg]", fontsize=10)
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="upper right", fontsize=9)

    axs[1].plot(t_rel, comp_result.pitch_deg, color="#2ca02c", linewidth=1.1, label="Complementary Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].plot(t_rel, eskf_result.pitch_deg, color="#d62728", linestyle="--", linewidth=1.2, label="ESKF Pitch [deg]")  # type: ignore[attr-defined]
    axs[1].set_ylabel("Pitch [deg]", fontsize=10)
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="upper right", fontsize=9)

    drift_norm = np.linalg.norm(strapdown_result.positions, axis=1)  # type: ignore[attr-defined]
    axs[2].plot(t_rel, drift_norm, color="#9467bd", linewidth=1.3, label=f"Strapdown |Δp| (final={drift_norm[-1]:.1f} m)")
    axs[2].set_xlabel("Elapsed Time [s]", fontsize=10)
    axs[2].set_ylabel("Position Drift [m]", fontsize=10)
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gt_attitude_error(
    eskf_gt_eval: dict[str, object],
    comp_gt_eval: dict[str, object],
    output_path: str | Path,
    title: str = "EuRoC V1_01_easy Ground-Truth Tilt Error: Attitude ESKF vs. Complementary Filter",
) -> Path:
    """Plot 3D gravity-tilt error against EuRoC ground truth over time."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    t_c = comp_gt_eval["timestamps"]
    e_c = comp_gt_eval["tilt_error_deg"]
    rmse_c = comp_gt_eval["tilt_rmse_deg"]

    t_e = eskf_gt_eval["timestamps"]
    e_e = eskf_gt_eval["tilt_error_deg"]
    rmse_e = eskf_gt_eval["tilt_rmse_deg"]

    ax.plot(t_c, e_c, color="#ff7f0e", alpha=0.75, linewidth=1.0, label=f"Complementary Filter (RMSE = {rmse_c:.2f}°)")  # type: ignore[arg-type]
    ax.plot(t_e, e_e, color="#1f77b4", linewidth=1.2, label=f"Attitude ESKF 6-state (RMSE = {rmse_e:.2f}°)")  # type: ignore[arg-type]
    ax.set_xlabel("Elapsed Time [s]", fontsize=10)
    ax.set_ylabel("3D Tilt Error vs. Ground Truth [deg]", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
