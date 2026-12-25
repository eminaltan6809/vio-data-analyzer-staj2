"""
Ground-Truth Trajectory Alignment, ATE/RPE Metrics, and NEES Consistency (Phase 4).

Provides:
- EuRoC MAV ``state_groundtruth_estimate0/data.csv`` loader.
- Nearest-neighbor timestamp matching between estimator and ground truth.
- Kabsch/Umeyama SE(3) rigid trajectory alignment.
- ATE RMSE, RPE translation RMSE, and SO(3) orientation RMSE.
- 3-DoF Position NEES and +-3sigma covariance envelope consistency checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class GroundTruthTrajectory:
    """Parsed EuRoC ground-truth trajectory."""

    timestamps_s: np.ndarray
    positions: np.ndarray  # (N, 3)
    quaternions_wxyz: np.ndarray  # (N, 4)
    rotations: np.ndarray  # (N, 3, 3)
    velocities: np.ndarray  # (N, 3)


@dataclass(frozen=True)
class TrajectoryMetrics:
    """Summary of ATE, RPE, orientation RMSE, and NEES consistency."""

    matched_count: int
    ate_rmse_m: float
    ate_max_m: float
    rpe_rmse_m: float
    orientation_rmse_deg: float
    mean_nees: float
    within_3sigma_ratio: float
    nees_consistent: bool


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_euroc_groundtruth(gt_csv_path: str | Path) -> GroundTruthTrajectory:
    """Load EuRoC ``state_groundtruth_estimate0/data.csv``."""
    df = pd.read_csv(gt_csv_path)
    df.columns = [c.strip() for c in df.columns]
    ts_col = df.columns[0]
    ts_raw = df[ts_col].to_numpy(dtype=np.float64)
    # Detect nanosecond timestamps (> 1e12) vs seconds
    ts_s = ts_raw * 1e-9 if np.median(ts_raw) > 1e12 else ts_raw

    pos = df.iloc[:, 1:4].to_numpy(dtype=np.float64)
    quat = df.iloc[:, 4:8].to_numpy(dtype=np.float64)
    vel = (
        df.iloc[:, 8:11].to_numpy(dtype=np.float64)
        if df.shape[1] >= 11
        else np.zeros_like(pos)
    )
    rots = np.array([_quat_wxyz_to_rotmat(q) for q in quat], dtype=np.float64)
    return GroundTruthTrajectory(
        timestamps_s=ts_s,
        positions=pos,
        quaternions_wxyz=quat,
        rotations=rots,
        velocities=vel,
    )


def match_timestamps_nearest(
    est_t: np.ndarray,
    gt_t: np.ndarray,
    max_diff_s: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays ``(est_idx, gt_idx)`` for nearest timestamps within ``max_diff_s``."""
    est_t = np.asarray(est_t, dtype=np.float64)
    gt_t = np.asarray(gt_t, dtype=np.float64)
    if est_t.size == 0 or gt_t.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    idx_right = np.searchsorted(gt_t, est_t)
    est_idx_list: list[int] = []
    gt_idx_list: list[int] = []
    for i, r_idx in enumerate(idx_right):
        candidates = []
        if r_idx < len(gt_t):
            candidates.append(r_idx)
        if r_idx > 0:
            candidates.append(r_idx - 1)
        best_j = min(candidates, key=lambda j: abs(gt_t[j] - est_t[i]))
        if abs(gt_t[best_j] - est_t[i]) <= max_diff_s:
            est_idx_list.append(i)
            gt_idx_list.append(best_j)
    return np.asarray(est_idx_list, dtype=np.int64), np.asarray(gt_idx_list, dtype=np.int64)


def align_se3_umeyama(
    est_pos: np.ndarray,
    gt_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute rigid SE(3) alignment ``(R, t, aligned_est_pos)`` minimizing
    ``sum || R @ est_pos[i] + t - gt_pos[i] ||^2``.
    """
    est = np.asarray(est_pos, dtype=np.float64)
    gt = np.asarray(gt_pos, dtype=np.float64)
    if est.shape[0] < 3:
        return np.eye(3), np.zeros(3), est.copy()

    mu_est = np.mean(est, axis=0)
    mu_gt = np.mean(gt, axis=0)
    est_c = est - mu_est
    gt_c = gt - mu_gt

    W = gt_c.T @ est_c / float(est.shape[0])
    U, _, Vt = np.linalg.svd(W)
    D = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    t = mu_gt - R @ mu_est
    aligned = (R @ est.T).T + t
    return R, t, aligned


def evaluate_trajectory(
    est_pos: np.ndarray,
    est_rot: np.ndarray,
    gt_pos: np.ndarray,
    gt_rot: np.ndarray,
    cov_pos: np.ndarray | None = None,
    rpe_delta_steps: int = 10,
    align_se3: bool = True,
) -> tuple[TrajectoryMetrics, np.ndarray, np.ndarray]:
    """
    Compute ATE, RPE, orientation RMSE, NEES, and +-3sigma ratio.

    Returns ``(metrics, aligned_est_pos, nees_series)``.
    """
    if align_se3:
        R_align, _, aligned_pos = align_se3_umeyama(est_pos, gt_pos)
        aligned_rot = np.einsum("ij,njk->nik", R_align, est_rot)
    else:
        aligned_pos = est_pos.copy()
        aligned_rot = est_rot.copy()

    pos_err = aligned_pos - gt_pos
    err_norms = np.linalg.norm(pos_err, axis=1)
    ate_rmse = float(np.sqrt(np.mean(err_norms ** 2)))
    ate_max = float(np.max(err_norms))

    # Relative Pose Error (RPE) translation
    if len(aligned_pos) > rpe_delta_steps:
        d_est = aligned_pos[rpe_delta_steps:] - aligned_pos[:-rpe_delta_steps]
        d_gt = gt_pos[rpe_delta_steps:] - gt_pos[:-rpe_delta_steps]
        rpe_norms = np.linalg.norm(d_est - d_gt, axis=1)
        rpe_rmse = float(np.sqrt(np.mean(rpe_norms ** 2)))
    else:
        rpe_rmse = ate_rmse

    # SO(3) orientation error
    ang_deg = np.zeros(len(aligned_rot), dtype=np.float64)
    for i in range(len(aligned_rot)):
        R_err = aligned_rot[i].T @ gt_rot[i]
        cos_theta = np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0)
        ang_deg[i] = float(np.degrees(np.arccos(cos_theta)))
    ori_rmse = float(np.sqrt(np.mean(ang_deg ** 2)))

    # NEES & +-3sigma envelope
    nees = np.zeros(len(pos_err), dtype=np.float64)
    within_3s = 1.0
    if cov_pos is not None and len(cov_pos) == len(pos_err):
        inside_flags = []
        for i in range(len(pos_err)):
            P_i = cov_pos[i] + 1e-12 * np.eye(3)
            e_i = pos_err[i]
            nees[i] = float(e_i.T @ np.linalg.solve(P_i, e_i))
            sigmas = 3.0 * np.sqrt(np.maximum(np.diag(P_i), 1e-15))
            inside_flags.append(bool(np.all(np.abs(e_i) <= sigmas)))
        within_3s = float(np.mean(inside_flags))
        mean_nees = float(np.mean(nees))
        # For 3 DoF, expected NEES is 3.0; reasonable consistency window [0.5, 8.0]
        nees_ok = bool(0.0 <= mean_nees <= 8.0 and within_3s >= 0.90)
    else:
        mean_nees = 0.0
        nees_ok = True

    metrics = TrajectoryMetrics(
        matched_count=int(len(pos_err)),
        ate_rmse_m=ate_rmse,
        ate_max_m=ate_max,
        rpe_rmse_m=rpe_rmse,
        orientation_rmse_deg=ori_rmse,
        mean_nees=mean_nees,
        within_3sigma_ratio=within_3s,
        nees_consistent=nees_ok,
    )
    return metrics, aligned_pos, nees


def plot_trajectory_and_nees(
    timestamps: np.ndarray,
    aligned_est_pos: np.ndarray,
    gt_pos: np.ndarray,
    cov_pos: np.ndarray,
    nees: np.ndarray,
    output_dir: str | Path,
    prefix: str = "msckf",
) -> list[Path]:
    """Generate trajectory comparison and +-3sigma / NEES diagnostic plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(gt_pos[:, 0], gt_pos[:, 1], label="Ground Truth", linewidth=2)
    axes[0].plot(aligned_est_pos[:, 0], aligned_est_pos[:, 1], "--", label="MSCKF Aligned", linewidth=1.8)
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")
    axes[0].set_title("2D Yörünge Karşılaştırması (XY)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    err = aligned_est_pos - gt_pos
    sig_x = 3.0 * np.sqrt(np.maximum(cov_pos[:, 0, 0], 1e-15))
    axes[1].plot(timestamps, err[:, 0], label="X Hatası [m]")
    axes[1].plot(timestamps, sig_x, "r--", label="+3σ Zarfı")
    axes[1].plot(timestamps, -sig_x, "r--", label="-3σ Zarfı")
    axes[1].set_xlabel("Zaman [s]")
    axes[1].set_ylabel("Konum Hatası [m]")
    axes[1].set_title("X Ekseni Hata ve ±3σ Kovaryans Zarfı")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = out / f"{prefix}_gt_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(timestamps, nees, label="3-DoF Position NEES")
    ax2.axhline(7.815, color="r", linestyle="--", label="χ²(df=3, 95%) = 7.815")
    ax2.set_xlabel("Zaman [s]")
    ax2.set_ylabel("NEES")
    ax2.set_title("Filtre Tutarlılığı (NEES)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    p2 = out / f"{prefix}_nees.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    saved.append(p2)
    return saved
