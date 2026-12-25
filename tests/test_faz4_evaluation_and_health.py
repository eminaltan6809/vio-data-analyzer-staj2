"""Faz 4 tests: Ground-Truth SE(3) alignment, ATE/RPE, NEES, and Sensor Health CLI."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.sensor_health_cli import run_sensor_health_check
from src.trajectory_evaluation import (
    align_se3_umeyama,
    evaluate_trajectory,
    load_euroc_groundtruth,
    match_timestamps_nearest,
    plot_trajectory_and_nees,
)


def test_euroc_gt_loader_and_matching(tmp_path: Path) -> None:
    # Always verify EuRoC GT parsing & matching on a deterministic sample in tmp_path
    sample_gt = tmp_path / "gt.csv"
    lines = ["#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z"]
    for i in range(150):
        ts_ns = 1_403_715_273_262_142_976 + i * 5_000_000
        lines.append(f"{ts_ns},{0.01*i:.6f},{0.005*i:.6f},1.0,1.0,0.0,0.0,0.0,0.2,0.1,0.0")
    sample_gt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    gt_path = Path("data/raw/euroc_V1_01_easy_gt.csv")
    target_path = gt_path if gt_path.exists() else sample_gt
    gt = load_euroc_groundtruth(target_path)
    assert len(gt.timestamps_s) > 100
    assert gt.positions.shape[1] == 3
    assert gt.rotations.shape[1:] == (3, 3)

    est_t = gt.timestamps_s[::10] + 0.001
    est_idx, gt_idx = match_timestamps_nearest(est_t, gt.timestamps_s, max_diff_s=0.01)
    assert len(est_idx) == len(est_t)
    assert len(gt_idx) == len(est_t)


def test_se3_alignment_ate_rpe_and_nees(tmp_path: Path) -> None:
    t = np.linspace(0.0, 5.0, 50)
    gt_pos = np.column_stack([np.cos(t), np.sin(t), 0.1 * t])
    gt_rot = np.repeat(np.eye(3)[None, :, :], len(t), axis=0)

    # Apply known rigid SE(3) offset + small noise to simulate estimator output
    theta = 0.25
    R_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t_true = np.array([1.5, -0.7, 0.3])
    est_pos = (R_true.T @ (gt_pos - t_true).T).T + 0.01 * np.sin(t)[:, None]
    est_rot = np.einsum("ij,njk->nik", R_true.T, gt_rot)
    cov_pos = np.repeat((0.05 ** 2 * np.eye(3))[None, :, :], len(t), axis=0)

    R_est, t_est, aligned = align_se3_umeyama(est_pos, gt_pos)
    assert np.allclose(R_est, R_true, atol=0.05)

    metrics, aligned_pos, nees = evaluate_trajectory(
        est_pos, est_rot, gt_pos, gt_rot, cov_pos=cov_pos, rpe_delta_steps=5
    )
    assert metrics.ate_rmse_m < 0.02
    assert metrics.rpe_rmse_m < 0.02
    assert metrics.orientation_rmse_deg < 2.0
    assert metrics.within_3sigma_ratio == 1.0
    assert metrics.nees_consistent is True

    plots = plot_trajectory_and_nees(t, aligned_pos, gt_pos, cov_pos, nees, tmp_path)
    assert all(p.exists() for p in plots)


def test_sensor_health_cli_on_synthetic_and_euroc() -> None:
    rep_syn = run_sensor_health_check("data/samples/synthetic_imu.csv", expected_hz=200.0)
    assert rep_syn["overall_healthy"] is True
    assert rep_syn["rate_ok"] is True
    assert rep_syn["has_nan"] is False

    rep_syn_euroc = run_sensor_health_check("data/samples/synthetic_euroc_imu.csv", expected_hz=200.0)
    assert rep_syn_euroc["overall_healthy"] is True
    assert rep_syn_euroc["imu_samples"] > 1000

    raw_euroc = Path("data/raw/euroc_V1_01_easy_imu0.csv")
    if raw_euroc.exists():
        rep_euroc = run_sensor_health_check(raw_euroc, expected_hz=200.0)
        assert rep_euroc["overall_healthy"] is True
        assert rep_euroc["imu_samples"] > 10000
