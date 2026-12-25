"""Faz 3 unit & end-to-end tests for Prototype MSCKF update layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.camera_calibration import euroc_v1_01_default_calibration
from src.msckf import (
    ImuNominalState,
    PrototypeMsckf,
    run_msckf_pipeline,
    triangulate_feature_gn,
)


def test_triangulate_feature_gn_accuracy() -> None:
    """Verify DLT + Gauss-Newton 3D triangulation recovers true landmark coordinates."""
    true_pt = np.array([1.2, -0.5, 5.0], dtype=np.float64)
    poses = [
        (np.eye(3), np.array([0.0, 0.0, 0.0])),
        (np.eye(3), np.array([0.6, 0.0, 0.0])),
        (np.eye(3), np.array([1.2, 0.2, 0.0])),
    ]
    obs = []
    for R_wc, p_wc in poses:
        p_c = R_wc.T @ (true_pt - p_wc)
        uv = np.array([p_c[0] / p_c[2], p_c[1] / p_c[2]])
        obs.append((R_wc, p_wc, uv))

    est_pt, ok = triangulate_feature_gn(obs)
    assert ok is True
    assert est_pt is not None
    assert np.allclose(est_pt, true_pt, atol=1e-5)


def test_stochastic_cloning_and_sliding_window_marginalization() -> None:
    calib = euroc_v1_01_default_calibration()
    msckf = PrototypeMsckf(calibration=calib, max_clones=4)
    for k in range(6):
        msckf.propagate_imu(0.05, np.array([0.0, 0.0, 9.80665]), np.zeros(3))
        msckf.augment_camera_clone(frame_id=k, timestamp_s=(k + 1) * 0.05)
        if len(msckf.clones) > msckf.max_clones:
            msckf.marginalize_oldest_clone()

    assert len(msckf.clones) == 4
    assert msckf.P.shape == (15 + 6 * 4, 15 + 6 * 4)
    assert np.all(np.linalg.eigvalsh(msckf.P) > 0.0)


def test_msckf_chi2_gating_and_end_to_end_pipeline() -> None:
    """Run end-to-end MSCKF on simulated constant-velocity motion with 3D landmarks."""
    calib = euroc_v1_01_default_calibration()
    dt_imu = 0.005  # 200 Hz
    n_imu = 400  # 2.0 s
    imu_t = np.arange(n_imu, dtype=np.float64) * dt_imu
    v_true = np.array([0.5, 0.0, 0.0], dtype=np.float64)

    imu_df = pd.DataFrame(
        {
            "timestamp": imu_t,
            "ax": np.zeros(n_imu),
            "ay": np.zeros(n_imu),
            "az": np.full(n_imu, 9.80665),
            "gx": np.zeros(n_imu),
            "gy": np.zeros(n_imu),
            "gz": np.zeros(n_imu),
        }
    )

    rng = np.random.default_rng(7)
    landmarks = rng.uniform(low=[-1.5, -1.5, 3.0], high=[2.5, 1.5, 7.0], size=(25, 3))
    T_ic = np.linalg.inv(calib.T_cam_imu)
    R_ic = T_ic[:3, :3]
    p_ic = T_ic[:3, 3]

    cam_obs = []
    for fid_cam in range(1, 39):  # 20 Hz camera frames
        t_cam = fid_cam * 0.05
        p_wi = v_true * t_cam
        R_wc = np.eye(3) @ R_ic
        p_wc = p_wi + p_ic
        feat_map = {}
        # Drop half the features mid-way to trigger MSCKF updates
        for lm_id, lm in enumerate(landmarks):
            if fid_cam > 15 and lm_id % 2 == 0:
                continue
            p_c = R_wc.T @ (lm - p_wc)
            if p_c[2] > 0.5:
                feat_map[lm_id] = np.array([p_c[0] / p_c[2], p_c[1] / p_c[2]])
        cam_obs.append((fid_cam, t_cam, feat_map))

    init_state = ImuNominalState(
        timestamp_s=0.0,
        R_wi=np.eye(3),
        v_w=v_true.copy(),
        p_w=np.zeros(3),
        bg=np.zeros(3),
        ba=np.zeros(3),
    )
    res = run_msckf_pipeline(
        imu_df=imu_df,
        calibration=calib,
        camera_observations_by_frame=cam_obs,
        initial_state=init_state,
        max_clones=10,
    )
    assert res.is_positive_definite is True
    assert res.min_eigval_P > 0.0
    assert res.accepted_updates > 0
    assert len(res.positions) > 10
    # Final position should stay close to true constant-velocity trajectory [1.0, 0, 0]
    assert np.linalg.norm(res.positions[-1] - v_true * res.timestamps[-1]) < 0.05
