"""
Prototype MSCKF (Multi-State Constraint Kalman Filter) Update Layer (Phase 3).

Implements:
- 15-state IMU error-state propagation (R_wi, v_w, p_w, b_g, b_a).
- Stochastic cloning of camera poses into state & covariance (6 DoF per clone).
- Sliding-window clone management and marginalization.
- Linear DLT + Gauss-Newton 3D feature triangulation.
- Reprojection residuals, pose/landmark Jacobians (H_X, H_f), and QR left-nullspace
  projection to decouple feature depth uncertainty.
- Chi-square (Mahalanobis) gating and Joseph-form Kalman measurement update.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.camera_calibration import CameraCalibration
from src.estimation import GRAVITY_MAG
from src.preintegration import _skew, _so3_exp


@dataclass
class ImuNominalState:
    """15-DoF nominal IMU state in world frame."""

    timestamp_s: float
    R_wi: np.ndarray  # (3, 3) IMU -> World
    v_w: np.ndarray  # (3,) m/s
    p_w: np.ndarray  # (3,) m
    bg: np.ndarray  # (3,) rad/s
    ba: np.ndarray  # (3,) m/s^2


@dataclass
class CameraClone:
    """Cloned camera pose in the MSCKF sliding window."""

    clone_id: int
    frame_id: int
    timestamp_s: float
    R_wc: np.ndarray  # (3, 3) Camera -> World
    p_wc: np.ndarray  # (3,) m


@dataclass
class MsckfResult:
    """Output trajectory and diagnostics from MSCKF run."""

    timestamps: np.ndarray
    positions: np.ndarray  # (N, 3)
    velocities: np.ndarray  # (N, 3)
    rotations: np.ndarray  # (N, 3, 3)
    covariances_pos: np.ndarray  # (N, 3, 3)
    accepted_updates: int
    rejected_updates: int
    min_eigval_P: float
    is_positive_definite: bool


def triangulate_feature_gn(
    observations_norm: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_iters: int = 10,
    min_depth: float = 0.1,
    max_depth: float = 200.0,
) -> tuple[np.ndarray | None, bool]:
    """
    Triangulate a 3D world point from >=2 normalized camera observations.

    Parameters
    ----------
    observations_norm : list of (R_wc, p_wc, uv_norm)
        Each item gives camera-to-world rotation ``R_wc`` (3x3), camera position
        ``p_wc`` (3,), and normalized image coordinates ``uv_norm`` (2,).

    Returns
    -------
    (p_w, success)
    """
    if len(observations_norm) < 2:
        return None, False

    # 1. Linear DLT initial estimate in world frame
    A_rows = []
    for R_wc, p_wc, uv in observations_norm:
        R_cw = R_wc.T
        t_cw = -R_cw @ p_wc
        P_mat = np.hstack([R_cw, t_cw.reshape(3, 1)])  # 3x4
        u, v = float(uv[0]), float(uv[1])
        A_rows.append(u * P_mat[2, :] - P_mat[0, :])
        A_rows.append(v * P_mat[2, :] - P_mat[1, :])

    A = np.asarray(A_rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X_hom = Vt[-1, :]
    if abs(X_hom[3]) < 1e-10:
        return None, False
    p_w = X_hom[:3] / X_hom[3]

    # 2. Gauss-Newton refinement minimizing normalized reprojection error
    for _ in range(max_iters):
        H_gn = np.zeros((3, 3), dtype=np.float64)
        b_gn = np.zeros(3, dtype=np.float64)
        for R_wc, p_wc, uv in observations_norm:
            R_cw = R_wc.T
            p_c = R_cw @ (p_w - p_wc)
            z = float(p_c[2])
            if abs(z) < 1e-6:
                return None, False
            pred = np.array([p_c[0] / z, p_c[1] / z], dtype=np.float64)
            err = np.asarray(uv, dtype=np.float64) - pred
            J_proj = (1.0 / z) * np.array(
                [[1.0, 0.0, -p_c[0] / z], [0.0, 1.0, -p_c[1] / z]],
                dtype=np.float64,
            )
            J = J_proj @ R_cw
            H_gn += J.T @ J
            b_gn += J.T @ err

        H_damped = H_gn + 1e-6 * np.eye(3)
        try:
            delta = np.linalg.solve(H_damped, b_gn)
        except np.linalg.LinAlgError:
            return None, False
        p_w = p_w + delta
        if float(np.linalg.norm(delta)) < 1e-6:
            break

    # Verify positive reasonable depth in all observing cameras
    for R_wc, p_wc, _ in observations_norm:
        p_c = R_wc.T @ (p_w - p_wc)
        if p_c[2] < min_depth or p_c[2] > max_depth:
            return None, False

    return p_w, True


class PrototypeMsckf:
    """
    Prototype Multi-State Constraint Kalman Filter (MSCKF) with stochastic cloning,
    QR left-nullspace projection, Chi-square gating, and Joseph-form covariance update.
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        initial_state: ImuNominalState | None = None,
        max_clones: int = 12,
        pixel_noise_norm: float = 1.5 / 458.0,
        gyro_noise_std: float = 0.015,
        accel_noise_std: float = 0.08,
        gyro_bias_rw: float = 1e-4,
        accel_bias_rw: float = 1e-3,
        chi2_confidence: float = 0.95,
    ) -> None:
        self.calib = calibration
        self.max_clones = max(3, int(max_clones))
        self.pixel_noise_norm = float(pixel_noise_norm)
        self.chi2_confidence = float(chi2_confidence)

        T_ic = np.linalg.inv(calibration.T_cam_imu)
        self._R_ic = T_ic[:3, :3].copy()
        self._p_ic = T_ic[:3, 3].copy()

        if initial_state is None:
            self.state = ImuNominalState(
                timestamp_s=0.0,
                R_wi=np.eye(3, dtype=np.float64),
                v_w=np.zeros(3, dtype=np.float64),
                p_w=np.zeros(3, dtype=np.float64),
                bg=np.zeros(3, dtype=np.float64),
                ba=np.zeros(3, dtype=np.float64),
            )
        else:
            self.state = initial_state

        # 15x15 initial IMU covariance
        self.P = np.diag(
            [1e-4] * 3 + [1e-3] * 3 + [1e-4] * 3 + [1e-5] * 3 + [1e-4] * 3
        ).astype(np.float64)

        self.clones: list[CameraClone] = []
        self._next_clone_id = 0
        self._gravity_w = np.array([0.0, 0.0, -GRAVITY_MAG], dtype=np.float64)

        self._gyro_var = gyro_noise_std ** 2
        self._accel_var = accel_noise_std ** 2
        self._bg_var = gyro_bias_rw ** 2
        self._ba_var = accel_bias_rw ** 2

        self.accepted_updates = 0
        self.rejected_updates = 0

    def propagate_imu(self, dt: float, accel_meas: np.ndarray, gyro_meas: np.ndarray) -> None:
        """Propagate 15-DoF IMU nominal state and full covariance over ``dt`` seconds."""
        if dt <= 0.0:
            return

        omega = np.asarray(gyro_meas, dtype=np.float64) - self.state.bg
        acc = np.asarray(accel_meas, dtype=np.float64) - self.state.ba

        R_prev = self.state.R_wi.copy()
        dR = _so3_exp(omega * dt)
        R_next = R_prev @ dR

        acc_w_prev = R_prev @ acc + self._gravity_w
        acc_w_next = R_next @ acc + self._gravity_w
        acc_w_mid = 0.5 * (acc_w_prev + acc_w_next)

        p_next = self.state.p_w + self.state.v_w * dt + 0.5 * acc_w_mid * (dt ** 2)
        v_next = self.state.v_w + acc_w_mid * dt

        self.state.timestamp_s += dt
        self.state.R_wi = R_next
        self.state.v_w = v_next
        self.state.p_w = p_next

        # Error-state transition F_d (15x15)
        F = np.zeros((15, 15), dtype=np.float64)
        F[0:3, 0:3] = -_skew(omega)
        F[0:3, 9:12] = -np.eye(3)
        F[3:6, 0:3] = -R_prev @ _skew(acc)
        F[3:6, 12:15] = -R_prev
        F[6:9, 3:6] = np.eye(3)

        F_d = np.eye(15, dtype=np.float64) + F * dt
        Q_d = np.zeros((15, 15), dtype=np.float64)
        Q_d[0:3, 0:3] = np.eye(3) * (self._gyro_var * dt)
        Q_d[3:6, 3:6] = np.eye(3) * (self._accel_var * dt)
        Q_d[9:12, 9:12] = np.eye(3) * (self._bg_var * dt)
        Q_d[12:15, 12:15] = np.eye(3) * (self._ba_var * dt)

        P_ii = F_d @ self.P[:15, :15] @ F_d.T + Q_d
        self.P[:15, :15] = 0.5 * (P_ii + P_ii.T)

        if self.P.shape[0] > 15:
            P_ic = F_d @ self.P[:15, 15:]
            self.P[:15, 15:] = P_ic
            self.P[15:, :15] = P_ic.T

    def augment_camera_clone(self, frame_id: int, timestamp_s: float) -> CameraClone:
        """
        Stochastic cloning: append current camera pose (derived from IMU state & T_cam_imu)
        to the sliding window and augment covariance ``P`` by 6 rows/cols.
        """
        R_wc = self.state.R_wi @ self._R_ic
        p_wc = self.state.p_w + self.state.R_wi @ self._p_ic

        clone = CameraClone(
            clone_id=self._next_clone_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            R_wc=R_wc,
            p_wc=p_wc,
        )
        self._next_clone_id += 1
        self.clones.append(clone)

        dim = self.P.shape[0]
        J_aug = np.zeros((6, dim), dtype=np.float64)
        # Camera orientation error in world frame ~= IMU orientation error in world frame
        J_aug[0:3, 0:3] = np.eye(3)
        # Camera position error: dp_wc = dp_wi - [R_wi * p_ic]_x * dtheta_wi
        J_aug[3:6, 0:3] = -_skew(self.state.R_wi @ self._p_ic)
        J_aug[3:6, 6:9] = np.eye(3)

        P_top_right = self.P @ J_aug.T
        P_bot_right = J_aug @ P_top_right + 1e-12 * np.eye(6, dtype=np.float64)
        P_new = np.block([[self.P, P_top_right], [P_top_right.T, P_bot_right]])
        self.P = 0.5 * (P_new + P_new.T)
        return clone

    def marginalize_oldest_clone(self) -> int | None:
        """Remove the oldest cloned camera pose from state and covariance."""
        if not self.clones:
            return None
        removed = self.clones.pop(0)
        # Oldest clone occupies indices [15:21]
        keep_idx = list(range(0, 15)) + list(range(21, self.P.shape[0]))
        self.P = self.P[np.ix_(keep_idx, keep_idx)]
        self.P = 0.5 * (self.P + self.P.T)
        return removed.clone_id

    def _compute_feature_jacobian_and_residual(
        self,
        clone_indices: list[int],
        uv_norm_list: list[np.ndarray],
        p_f_w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute stacked residual ``r``, state Jacobian ``H_X``, and feature Jacobian ``H_f``
        for one triangulated 3D landmark observed across ``clone_indices``.
        """
        m = len(clone_indices)
        dim = self.P.shape[0]
        r = np.zeros(2 * m, dtype=np.float64)
        H_X = np.zeros((2 * m, dim), dtype=np.float64)
        H_f = np.zeros((2 * m, 3), dtype=np.float64)

        for j, (c_idx, uv) in enumerate(zip(clone_indices, uv_norm_list)):
            clone = self.clones[c_idx]
            R_cw = clone.R_wc.T
            diff_w = p_f_w - clone.p_wc
            p_c = R_cw @ diff_w
            z = float(p_c[2])

            pred = np.array([p_c[0] / z, p_c[1] / z], dtype=np.float64)
            r[2 * j : 2 * j + 2] = np.asarray(uv, dtype=np.float64) - pred

            J_proj = (1.0 / z) * np.array(
                [[1.0, 0.0, -p_c[0] / z], [0.0, 1.0, -p_c[1] / z]],
                dtype=np.float64,
            )
            H_f[2 * j : 2 * j + 2, :] = J_proj @ R_cw

            col_start = 15 + 6 * c_idx
            # d(p_c)/d(dtheta_wc) = R_cw * [p_f_w - p_wc]_x ; d(p_c)/d(dp_wc) = -R_cw
            H_X[2 * j : 2 * j + 2, col_start : col_start + 3] = J_proj @ R_cw @ _skew(diff_w)
            H_X[2 * j : 2 * j + 2, col_start + 3 : col_start + 6] = -J_proj @ R_cw

        return r, H_X, H_f

    def update_with_features(
        self,
        feature_observations: list[list[tuple[int, np.ndarray]]],
    ) -> tuple[int, int]:
        """
        Perform MSCKF measurement update using a batch of tracked features.

        Parameters
        ----------
        feature_observations : list of feature tracks
            Each feature track is a list of ``(clone_id, uv_norm)`` pairs.

        Returns
        -------
        (accepted_count, rejected_count)
        """
        clone_id_to_idx = {c.clone_id: idx for idx, c in enumerate(self.clones)}
        H_o_list: list[np.ndarray] = []
        r_o_list: list[np.ndarray] = []

        accepted = 0
        rejected = 0

        for track in feature_observations:
            valid_obs = [(clone_id_to_idx[cid], uv) for cid, uv in track if cid in clone_id_to_idx]
            if len(valid_obs) < 2:
                continue

            tri_input = [
                (self.clones[c_idx].R_wc, self.clones[c_idx].p_wc, uv)
                for c_idx, uv in valid_obs
            ]
            p_f_w, ok = triangulate_feature_gn(tri_input)
            if not ok or p_f_w is None:
                rejected += 1
                continue

            c_indices = [c_idx for c_idx, _ in valid_obs]
            uv_list = [uv for _, uv in valid_obs]
            r, H_X, H_f = self._compute_feature_jacobian_and_residual(c_indices, uv_list, p_f_w)

            # QR Left-Nullspace Projection (eliminates 3D feature uncertainty)
            Q_full, _ = np.linalg.qr(H_f, mode="complete")
            Q_null = Q_full[:, 3:]  # (2m, 2m - 3)
            if Q_null.shape[1] == 0:
                continue

            H_o = Q_null.T @ H_X
            r_o = Q_null.T @ r
            df = r_o.shape[0]
            R_o = (self.pixel_noise_norm ** 2) * np.eye(df, dtype=np.float64)

            # Chi-square (Mahalanobis) gating
            S = H_o @ self.P @ H_o.T + R_o
            try:
                mahal_sq = float(r_o.T @ np.linalg.solve(S, r_o))
            except np.linalg.LinAlgError:
                rejected += 1
                continue

            thresh = float(chi2.ppf(self.chi2_confidence, df=df))
            if mahal_sq > thresh:
                rejected += 1
                continue

            H_o_list.append(H_o)
            r_o_list.append(r_o)
            accepted += 1

        self.accepted_updates += accepted
        self.rejected_updates += rejected

        if not H_o_list:
            return accepted, rejected

        H_stack = np.vstack(H_o_list)
        r_stack = np.concatenate(r_o_list)

        # QR measurement compression when H_stack is tall
        if H_stack.shape[0] > H_stack.shape[1]:
            Q_c, R_c = np.linalg.qr(H_stack, mode="reduced")
            H_upd = R_c
            r_upd = Q_c.T @ r_stack
        else:
            H_upd = H_stack
            r_upd = r_stack

        m_upd = H_upd.shape[0]
        R_upd = (self.pixel_noise_norm ** 2) * np.eye(m_upd, dtype=np.float64)
        S_upd = H_upd @ self.P @ H_upd.T + R_upd
        K = np.linalg.solve(S_upd, H_upd @ self.P).T  # (dim, m_upd)

        delta_x = K @ r_upd
        # Joseph-form covariance update for numerical stability & PD preservation
        I_KH = np.eye(self.P.shape[0], dtype=np.float64) - K @ H_upd
        P_upd = I_KH @ self.P @ I_KH.T + K @ R_upd @ K.T
        self.P = 0.5 * (P_upd + P_upd.T)

        # Inject error state into IMU nominal state and cloned poses
        self.state.R_wi = _so3_exp(delta_x[0:3]) @ self.state.R_wi
        self.state.v_w = self.state.v_w + delta_x[3:6]
        self.state.p_w = self.state.p_w + delta_x[6:9]
        self.state.bg = self.state.bg + delta_x[9:12]
        self.state.ba = self.state.ba + delta_x[12:15]

        for idx, clone in enumerate(self.clones):
            s = 15 + 6 * idx
            clone.R_wc = _so3_exp(delta_x[s : s + 3]) @ clone.R_wc
            clone.p_wc = clone.p_wc + delta_x[s + 3 : s + 6]

        return accepted, rejected


def run_msckf_pipeline(
    imu_df: pd.DataFrame,
    calibration: CameraCalibration,
    camera_observations_by_frame: list[tuple[int, float, dict[int, np.ndarray]]],
    initial_state: ImuNominalState | None = None,
    max_clones: int = 12,
) -> MsckfResult:
    """
    Run end-to-end prototype MSCKF over an IMU DataFrame and camera frame observations.

    Parameters
    ----------
    camera_observations_by_frame : list of (frame_id, timestamp_s, {feature_id: uv_norm})
    """
    msckf = PrototypeMsckf(calibration=calibration, initial_state=initial_state, max_clones=max_clones)

    imu_ts = imu_df["timestamp"].to_numpy(dtype=np.float64)
    imu_acc = imu_df[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    imu_gyr = imu_df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64)

    cam_idx = 0
    num_cam = len(camera_observations_by_frame)
    # Map feature_id -> list of (clone_id, uv_norm)
    active_tracks: dict[int, list[tuple[int, np.ndarray]]] = {}

    out_t: list[float] = []
    out_p: list[np.ndarray] = []
    out_v: list[np.ndarray] = []
    out_R: list[np.ndarray] = []
    out_P_pos: list[np.ndarray] = []
    min_eig = float(np.min(np.linalg.eigvalsh(msckf.P)))

    for i in range(1, len(imu_ts)):
        dt = float(imu_ts[i] - imu_ts[i - 1])
        msckf.propagate_imu(dt, imu_acc[i], imu_gyr[i])

        while cam_idx < num_cam and camera_observations_by_frame[cam_idx][1] <= imu_ts[i] + 1e-6:
            frame_id, cam_t, feat_map = camera_observations_by_frame[cam_idx]
            clone = msckf.augment_camera_clone(frame_id=frame_id, timestamp_s=cam_t)

            # Update tracks with current frame observations & identify lost features
            observed_fids = set(feat_map.keys())
            for fid, uv_norm in feat_map.items():
                active_tracks.setdefault(fid, []).append((clone.clone_id, uv_norm))

            lost_fids = [fid for fid in list(active_tracks.keys()) if fid not in observed_fids]
            update_batch = [active_tracks.pop(fid) for fid in lost_fids if len(active_tracks[fid]) >= 2]

            if len(msckf.clones) > msckf.max_clones:
                oldest_cid = msckf.marginalize_oldest_clone()
                # Also trigger update on remaining tracks referencing oldest clone
                for fid in list(active_tracks.keys()):
                    if any(cid == oldest_cid for cid, _ in active_tracks[fid]):
                        trk = active_tracks.pop(fid)
                        if len(trk) >= 2:
                            update_batch.append(trk)

            if update_batch:
                msckf.update_with_features(update_batch)

            eig_now = float(np.min(np.linalg.eigvalsh(msckf.P)))
            min_eig = min(min_eig, eig_now)
            out_t.append(msckf.state.timestamp_s)
            out_p.append(msckf.state.p_w.copy())
            out_v.append(msckf.state.v_w.copy())
            out_R.append(msckf.state.R_wi.copy())
            out_P_pos.append(msckf.P[6:9, 6:9].copy())
            cam_idx += 1

    return MsckfResult(
        timestamps=np.asarray(out_t, dtype=np.float64),
        positions=np.asarray(out_p, dtype=np.float64) if out_p else np.empty((0, 3)),
        velocities=np.asarray(out_v, dtype=np.float64) if out_v else np.empty((0, 3)),
        rotations=np.asarray(out_R, dtype=np.float64) if out_R else np.empty((0, 3, 3)),
        covariances_pos=np.asarray(out_P_pos, dtype=np.float64) if out_P_pos else np.empty((0, 3, 3)),
        accepted_updates=msckf.accepted_updates,
        rejected_updates=msckf.rejected_updates,
        min_eigval_P=min_eig,
        is_positive_definite=bool(min_eig > 0.0),
    )
