"""
IMU Kinematic Dead-Reckoning & Attitude Estimation Prototypes (Complementary & ESKF).

NOTE ON SCOPE:
This module provides educational and diagnostic IMU-only estimation prototypes
(strapdown integration drift demonstration, Complementary Filter, and a 6-state
Attitude Error-State Kalman Filter) to connect the sensor analysis outputs of
VIO Data Analyzer to the theory in ``docs/KALMAN_FILTERS.md``. It is NOT a full
visual-inertial MSCKF estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

GRAVITY_MAG = 9.80665


@dataclass(frozen=True)
class StrapdownResult:
    """Output of 6-DoF IMU strapdown dead-reckoning integration."""

    timestamps: np.ndarray
    positions: np.ndarray  # (N, 3) meters
    velocities: np.ndarray  # (N, 3) m/s
    euler_deg: np.ndarray  # (N, 3) roll, pitch, yaw in degrees
    final_position_drift_m: float
    final_speed_m_s: float


@dataclass(frozen=True)
class AttitudeEstimateResult:
    """Output of Attitude Complementary Filter or Attitude ESKF."""

    method: str
    timestamps: np.ndarray
    roll_deg: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray
    quaternions_wxyz: np.ndarray  # (N, 4)
    final_gyro_bias: tuple[float, float, float]


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3D rotation vector (rad) to unit wxyz quaternion via exponential map."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        half = 0.5 * rotvec
        return _quat_normalize(np.array([1.0, half[0], half[1], half[2]], dtype=np.float64))
    axis = rotvec / angle
    half_angle = 0.5 * angle
    s = float(np.sin(half_angle))
    return np.array([np.cos(half_angle), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternion (body-to-world R_WB) to 3x3 rotation matrix."""
    w, x, y, z = _quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_to_euler_deg(q: np.ndarray) -> tuple[float, float, float]:
    """Convert unit wxyz quaternion to ZYX Euler angles (roll, pitch, yaw) in degrees."""
    w, x, y, z = _quat_normalize(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return float(np.degrees(roll)), float(np.degrees(pitch)), float(np.degrees(yaw))


def _euler_rad_to_quat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Convert roll, pitch, yaw (rad) to unit wxyz quaternion."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return _quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _initial_tilt_from_accel(ax: float, ay: float, az: float) -> tuple[float, float]:
    """Compute initial roll and pitch (rad) from specific force vector at rest."""
    roll = float(np.arctan2(ay, az))
    pitch = float(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
    return roll, pitch


def run_strapdown_dead_reckoning(
    df: pd.DataFrame,
    gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    align_initial_gravity: bool = True,
) -> StrapdownResult:
    """
    Perform pure IMU strapdown dead-reckoning integration (no visual updates).

    Demonstrates unbounded position and velocity drift caused by IMU noise, bias,
    and attitude error integration over time.
    """
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    acc = df[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    gyr = df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64) - np.asarray(gyro_bias, dtype=np.float64)

    n = ts.size
    positions = np.zeros((n, 3), dtype=np.float64)
    velocities = np.zeros((n, 3), dtype=np.float64)
    euler_deg = np.zeros((n, 3), dtype=np.float64)

    if align_initial_gravity:
        init_n = min(n, 20)
        m_acc = np.mean(acc[:init_n], axis=0)
        r0, p0 = _initial_tilt_from_accel(float(m_acc[0]), float(m_acc[1]), float(m_acc[2]))
        q = _euler_rad_to_quat(r0, p0, 0.0)
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    euler_deg[0] = _quat_to_euler_deg(q)
    g_world = np.array([0.0, 0.0, GRAVITY_MAG], dtype=np.float64)

    for k in range(1, n):
        dt = float(ts[k] - ts[k - 1])
        if dt <= 0.0:
            positions[k] = positions[k - 1]
            velocities[k] = velocities[k - 1]
            euler_deg[k] = euler_deg[k - 1]
            continue

        omega_mid = 0.5 * (gyr[k - 1] + gyr[k])
        dq = _quat_from_rotvec(omega_mid * dt)
        q_next = _quat_normalize(_quat_multiply(q, dq))

        r_wb_prev = _quat_to_rotmat(q)
        r_wb_next = _quat_to_rotmat(q_next)
        a_world_prev = r_wb_prev @ acc[k - 1] - g_world
        a_world_next = r_wb_next @ acc[k] - g_world
        a_world_mid = 0.5 * (a_world_prev + a_world_next)

        velocities[k] = velocities[k - 1] + a_world_mid * dt
        positions[k] = positions[k - 1] + velocities[k - 1] * dt + 0.5 * a_world_mid * (dt * dt)
        q = q_next
        euler_deg[k] = _quat_to_euler_deg(q)

    return StrapdownResult(
        timestamps=ts,
        positions=positions,
        velocities=velocities,
        euler_deg=euler_deg,
        final_position_drift_m=float(np.linalg.norm(positions[-1])),
        final_speed_m_s=float(np.linalg.norm(velocities[-1])),
    )


def run_complementary_attitude_filter(
    df: pd.DataFrame,
    alpha: float = 0.98,
) -> AttitudeEstimateResult:
    """
    Estimate Roll, Pitch, and Yaw using a discrete Complementary Filter.

    ``alpha`` weights high-frequency gyroscope integration vs. ``(1 - alpha)``
    low-frequency accelerometer gravity tilt correction.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    ts = df["timestamp"].to_numpy(dtype=np.float64)
    acc = df[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    gyr = df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64)
    n = ts.size

    roll_arr = np.zeros(n, dtype=np.float64)
    pitch_arr = np.zeros(n, dtype=np.float64)
    yaw_arr = np.zeros(n, dtype=np.float64)
    quats = np.zeros((n, 4), dtype=np.float64)

    r0, p0 = _initial_tilt_from_accel(float(acc[0, 0]), float(acc[0, 1]), float(acc[0, 2]))
    roll, pitch, yaw = r0, p0, 0.0
    roll_arr[0], pitch_arr[0], yaw_arr[0] = np.degrees(roll), np.degrees(pitch), 0.0
    quats[0] = _euler_rad_to_quat(roll, pitch, yaw)

    for k in range(1, n):
        dt = float(ts[k] - ts[k - 1])
        if dt > 0.0:
            roll_g = roll + float(gyr[k, 0]) * dt
            pitch_g = pitch + float(gyr[k, 1]) * dt
            yaw = yaw + float(gyr[k, 2]) * dt

            acc_norm = float(np.linalg.norm(acc[k]))
            if abs(acc_norm - GRAVITY_MAG) < 2.0:
                roll_a, pitch_a = _initial_tilt_from_accel(
                    float(acc[k, 0]), float(acc[k, 1]), float(acc[k, 2])
                )
                roll = alpha * roll_g + (1.0 - alpha) * roll_a
                pitch = alpha * pitch_g + (1.0 - alpha) * pitch_a
            else:
                roll, pitch = roll_g, pitch_g

        roll_arr[k] = float(np.degrees(roll))
        pitch_arr[k] = float(np.degrees(pitch))
        yaw_arr[k] = float(np.degrees(yaw))
        quats[k] = _euler_rad_to_quat(roll, pitch, yaw)

    return AttitudeEstimateResult(
        method=f"Complementary Filter (alpha={alpha:.2f})",
        timestamps=ts,
        roll_deg=roll_arr,
        pitch_deg=pitch_arr,
        yaw_deg=yaw_arr,
        quaternions_wxyz=quats,
        final_gyro_bias=(0.0, 0.0, 0.0),
    )


def run_attitude_eskf(
    df: pd.DataFrame,
    gyro_noise_std: float = 0.015,
    gyro_bias_rw_std: float = 1e-4,
    accel_meas_std: float = 0.25,
    accel_gate_m_s2: float = 1.5,
) -> AttitudeEstimateResult:
    """
    Estimate 3D Attitude and Gyroscope Bias using a 6-state Error-State Kalman Filter (ESKF).

    Nominal state: ``(q_wb, b_g)``
    Error state:   ``[delta_theta (3), delta_b_g (3)]^T`` in R^6.
    Measurement:   Normalized gravity direction in body frame from accelerometer,
                   gated by ``| ||a_m|| - g | < accel_gate_m_s2``.
    """
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    acc = df[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    gyr = df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64)
    n = ts.size

    r0, p0 = _initial_tilt_from_accel(float(acc[0, 0]), float(acc[0, 1]), float(acc[0, 2]))
    q = _euler_rad_to_quat(r0, p0, 0.0)
    bg = np.zeros(3, dtype=np.float64)

    P = np.diag([0.05, 0.05, 0.05, 0.01, 0.01, 0.01]).astype(np.float64)
    R_meas = (accel_meas_std / GRAVITY_MAG) ** 2 * np.eye(3, dtype=np.float64)
    g_unit_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    roll_arr = np.zeros(n, dtype=np.float64)
    pitch_arr = np.zeros(n, dtype=np.float64)
    yaw_arr = np.zeros(n, dtype=np.float64)
    quats = np.zeros((n, 4), dtype=np.float64)

    roll_arr[0], pitch_arr[0], yaw_arr[0] = _quat_to_euler_deg(q)
    quats[0] = q

    for k in range(1, n):
        dt = float(ts[k] - ts[k - 1])
        if dt > 0.0:
            omega = gyr[k] - bg
            q = _quat_normalize(_quat_multiply(q, _quat_from_rotvec(omega * dt)))

            # Discrete error-state transition F = I + F_c * dt
            F = np.eye(6, dtype=np.float64)
            F[0:3, 0:3] = np.eye(3) - _skew(omega) * dt
            F[0:3, 3:6] = -np.eye(3) * dt

            Q = np.zeros((6, 6), dtype=np.float64)
            Q[0:3, 0:3] = (gyro_noise_std**2) * dt * np.eye(3)
            Q[3:6, 3:6] = (gyro_bias_rw_std**2) * dt * np.eye(3)

            P = F @ P @ F.T + Q

            # Gravity-vector measurement update when dynamic acceleration is low
            acc_norm = float(np.linalg.norm(acc[k]))
            if acc_norm > 1e-3 and abs(acc_norm - GRAVITY_MAG) < accel_gate_m_s2:
                z = acc[k] / acc_norm
                R_wb = _quat_to_rotmat(q)
                g_pred_body = R_wb.T @ g_unit_world
                y_res = z - g_pred_body

                H = np.zeros((3, 6), dtype=np.float64)
                H[0:3, 0:3] = _skew(g_pred_body)

                S = H @ P @ H.T + R_meas
                K = P @ H.T @ np.linalg.inv(S)
                dx = K @ y_res

                # Inject error state into nominal state
                q = _quat_normalize(_quat_multiply(q, _quat_from_rotvec(dx[0:3])))
                bg = bg + dx[3:6]

                I_KH = np.eye(6) - K @ H
                P = I_KH @ P @ I_KH.T + K @ R_meas @ K.T

        roll_arr[k], pitch_arr[k], yaw_arr[k] = _quat_to_euler_deg(q)
        quats[k] = q

    return AttitudeEstimateResult(
        method="Attitude ESKF (6-state)",
        timestamps=ts,
        roll_deg=roll_arr,
        pitch_deg=pitch_arr,
        yaw_deg=yaw_arr,
        quaternions_wxyz=quats,
        final_gyro_bias=(float(bg[0]), float(bg[1]), float(bg[2])),
    )


def evaluate_attitude_against_euroc_gt(
    estimate: AttitudeEstimateResult,
    gt_csv_path: str | Path,
    imu_start_timestamp_ns: int | None = None,
) -> dict[str, object]:
    """
    Compare estimated attitude against an EuRoC ``state_groundtruth_estimate0/data.csv``.

    Aligns IMU relative timestamps with ground-truth nanosecond timestamps (using
    ``imu_start_timestamp_ns`` when provided) and computes both Euler Roll/Pitch RMSE
    and yaw-invariant 3D gravity-tilt error in degrees.

    Returns
    -------
    dict[str, object]
        ``tilt_rmse_deg``, ``roll_rmse_deg``, ``pitch_rmse_deg``, ``matched_samples``,
        ``timestamps``, and ``tilt_error_deg``.
    """
    gt_df = pd.read_csv(gt_csv_path)
    gt_df.columns = [c.strip() for c in gt_df.columns]
    ts_col = [c for c in gt_df.columns if "timestamp" in c][0]

    gt_ts_ns = gt_df[ts_col].to_numpy(dtype=np.int64)
    ref_ns = int(imu_start_timestamp_ns) if imu_start_timestamp_ns is not None else int(gt_ts_ns[0])
    gt_ts_s = (gt_ts_ns - ref_ns).astype(np.float64) * 1e-9

    qw = gt_df["q_RS_w []"].to_numpy(dtype=np.float64)
    qx = gt_df["q_RS_x []"].to_numpy(dtype=np.float64)
    qy = gt_df["q_RS_y []"].to_numpy(dtype=np.float64)
    qz = gt_df["q_RS_z []"].to_numpy(dtype=np.float64)

    est_t = estimate.timestamps - estimate.timestamps[0]
    in_range = (est_t >= gt_ts_s[0]) & (est_t <= gt_ts_s[-1])
    est_t_valid = est_t[in_range]
    est_quats_valid = estimate.quaternions_wxyz[in_range]
    est_roll_valid = estimate.roll_deg[in_range]
    est_pitch_valid = estimate.pitch_deg[in_range]

    # Nearest-neighbor lookup in sorted gt_ts_s
    idx = np.searchsorted(gt_ts_s, est_t_valid, side="left")
    idx = np.clip(idx, 1, len(gt_ts_s) - 1)
    prev_closer = np.abs(est_t_valid - gt_ts_s[idx - 1]) < np.abs(est_t_valid - gt_ts_s[idx])
    idx = np.where(prev_closer, idx - 1, idx)

    g_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tilt_err_deg = np.zeros(est_t_valid.size, dtype=np.float64)
    gt_roll_matched = np.zeros(est_t_valid.size, dtype=np.float64)
    gt_pitch_matched = np.zeros(est_t_valid.size, dtype=np.float64)

    for k in range(est_t_valid.size):
        j = int(idx[k])
        q_gt = np.array([qw[j], qx[j], qy[j], qz[j]], dtype=np.float64)
        R_gt = _quat_to_rotmat(q_gt)
        R_est = _quat_to_rotmat(est_quats_valid[k])

        g_gt_body = R_gt.T @ g_world
        g_est_body = R_est.T @ g_world
        cos_ang = float(np.clip(np.dot(g_gt_body, g_est_body), -1.0, 1.0))
        tilt_err_deg[k] = float(np.degrees(np.arccos(cos_ang)))

        r_g, p_g, _ = _quat_to_euler_deg(q_gt)
        gt_roll_matched[k] = r_g
        gt_pitch_matched[k] = p_g

    roll_err = ((est_roll_valid - gt_roll_matched + 180.0) % 360.0) - 180.0
    pitch_err = ((est_pitch_valid - gt_pitch_matched + 180.0) % 360.0) - 180.0

    return {
        "tilt_rmse_deg": float(np.sqrt(np.mean(np.square(tilt_err_deg)))),
        "roll_rmse_deg": float(np.sqrt(np.mean(np.square(roll_err)))),
        "pitch_rmse_deg": float(np.sqrt(np.mean(np.square(pitch_err)))),
        "matched_samples": int(est_t_valid.size),
        "timestamps": est_t_valid,
        "tilt_error_deg": tilt_err_deg,
    }
