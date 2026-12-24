"""
On-Manifold IMU Pre-integration module (Forster et al., 2017) for VIO Data Analyzer.

Computes relative pre-integrated IMU measurements between consecutive camera
keyframe intervals (e.g., 20 Hz -> dt_cam = 50 ms):
- Delta Rotation    Delta_R_ij in SO(3)
- Delta Velocity    Delta_v_ij in R^3
- Delta Position    Delta_p_ij in R^3
- 9x9 Tangent-Space Covariance Propagation (delta_theta, delta_v, delta_p)

Used in modern VIO/SLAM backends (VINS-Mono, GTSAM, Kimera-VIO, ORB-SLAM3)
to avoid re-integrating hundreds of IMU samples on every visual optimization step.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreintegratedInterval:
    """One camera-rate pre-integrated IMU factor between t_start and t_end."""

    index: int
    t_start: float
    t_end: float
    duration_s: float
    imu_sample_count: int
    delta_R: np.ndarray  # (3, 3)
    delta_v: np.ndarray  # (3,)
    delta_p: np.ndarray  # (3,)
    covariance_9x9: np.ndarray  # (9, 9)
    delta_rot_deg: float
    delta_v_norm: float
    delta_p_norm: float
    pos_sigma_norm: float


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _so3_exp(omega_dt: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' formula."""
    theta = float(np.linalg.norm(omega_dt))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + _skew(omega_dt)
    K = _skew(omega_dt / theta)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def preintegrate_imu_segment(
    ts: np.ndarray,
    acc: np.ndarray,
    gyr: np.ndarray,
    interval_index: int = 0,
    gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    accel_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gyro_noise_std: float = 0.015,
    accel_noise_std: float = 0.08,
) -> PreintegratedInterval:
    """
    Pre-integrate a single IMU segment ``[t_0, ..., t_M]`` on SO(3) x R^3 x R^3.
    """
    bg = np.asarray(gyro_bias, dtype=np.float64)
    ba = np.asarray(accel_bias, dtype=np.float64)

    dR = np.eye(3, dtype=np.float64)
    dv = np.zeros(3, dtype=np.float64)
    dp = np.zeros(3, dtype=np.float64)
    P = np.zeros((9, 9), dtype=np.float64)  # [d_theta(0:3), d_v(3:6), d_p(6:9)]

    Q_imu = np.zeros((6, 6), dtype=np.float64)
    Q_imu[0:3, 0:3] = (gyro_noise_std**2) * np.eye(3)
    Q_imu[3:6, 3:6] = (accel_noise_std**2) * np.eye(3)

    for k in range(1, ts.size):
        dt = float(ts[k] - ts[k - 1])
        if dt <= 0.0:
            continue

        w = 0.5 * (gyr[k - 1] + gyr[k]) - bg
        a = 0.5 * (acc[k - 1] + acc[k]) - ba

        dR_step = _so3_exp(w * dt)
        a_local = dR @ a

        # Linearized error propagation A * P * A^T + B * Q_imu * B^T
        A = np.eye(9, dtype=np.float64)
        A[0:3, 0:3] = dR_step.T
        A[3:6, 0:3] = -dR @ _skew(a) * dt
        A[6:9, 0:3] = -0.5 * dR @ _skew(a) * (dt * dt)
        A[6:9, 3:6] = np.eye(3) * dt

        B = np.zeros((9, 6), dtype=np.float64)
        B[0:3, 0:3] = np.eye(3) * dt
        B[3:6, 3:6] = dR * dt
        B[6:9, 3:6] = 0.5 * dR * (dt * dt)

        P = A @ P @ A.T + B @ (Q_imu / max(dt, 1e-6)) @ B.T

        # State update (order matters: dp uses old dv, dv uses old dR)
        dp = dp + dv * dt + 0.5 * a_local * (dt * dt)
        dv = dv + a_local * dt
        dR = dR @ dR_step

    trace_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(trace_val)))
    pos_sigma = float(np.sqrt(np.trace(P[6:9, 6:9])))

    return PreintegratedInterval(
        index=interval_index,
        t_start=float(ts[0]),
        t_end=float(ts[-1]),
        duration_s=float(ts[-1] - ts[0]),
        imu_sample_count=int(ts.size),
        delta_R=dR,
        delta_v=dv,
        delta_p=dp,
        covariance_9x9=P,
        delta_rot_deg=rot_deg,
        delta_v_norm=float(np.linalg.norm(dv)),
        delta_p_norm=float(np.linalg.norm(dp)),
        pos_sigma_norm=pos_sigma,
    )


def run_camera_rate_preintegration(
    df: pd.DataFrame,
    camera_rate_hz: float = 20.0,
    gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    accel_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gyro_noise_std: float = 0.015,
    accel_noise_std: float = 0.08,
) -> list[PreintegratedInterval]:
    """
    Partition an IMU DataFrame into simulated camera keyframe windows (e.g., 20 Hz -> 50 ms)
    and run On-Manifold IMU Pre-integration on each window.
    """
    if camera_rate_hz <= 0.0:
        raise ValueError("camera_rate_hz must be positive.")

    ts = df["timestamp"].to_numpy(dtype=np.float64)
    acc = df[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    gyr = df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64)

    dt_cam = 1.0 / float(camera_rate_hz)
    t_edges = np.arange(ts[0], ts[-1], dt_cam, dtype=np.float64)
    if t_edges.size < 2:
        return [
            preintegrate_imu_segment(
                ts,
                acc,
                gyr,
                interval_index=0,
                gyro_bias=gyro_bias,
                accel_bias=accel_bias,
                gyro_noise_std=gyro_noise_std,
                accel_noise_std=accel_noise_std,
            )
        ]

    intervals: list[PreintegratedInterval] = []
    for idx in range(len(t_edges) - 1):
        i_start = int(np.searchsorted(ts, t_edges[idx], side="left"))
        i_end = int(np.searchsorted(ts, t_edges[idx + 1], side="right"))
        if i_end - i_start < 2:
            continue
        intervals.append(
            preintegrate_imu_segment(
                ts[i_start:i_end],
                acc[i_start:i_end],
                gyr[i_start:i_end],
                interval_index=len(intervals),
                gyro_bias=gyro_bias,
                accel_bias=accel_bias,
                gyro_noise_std=gyro_noise_std,
                accel_noise_std=accel_noise_std,
            )
        )
    return intervals


def preintegration_summary_dataframe(intervals: list[PreintegratedInterval]) -> pd.DataFrame:
    """Convert a list of ``PreintegratedInterval`` objects into a summary DataFrame."""
    return pd.DataFrame(
        [
            {
                "interval": iv.index,
                "t_start": iv.t_start,
                "t_end": iv.t_end,
                "duration_s": iv.duration_s,
                "imu_samples": iv.imu_sample_count,
                "delta_rot_deg": iv.delta_rot_deg,
                "delta_v_norm": iv.delta_v_norm,
                "delta_p_norm": iv.delta_p_norm,
                "pos_sigma_norm": iv.pos_sigma_norm,
            }
            for iv in intervals
        ]
    )
