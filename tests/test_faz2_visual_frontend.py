"""Faz 2 unit & integration tests for camera calibration and visual feature tracking."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.camera_calibration import (
    check_camera_imu_time_alignment,
    euroc_v1_01_default_calibration,
    load_kalibr_yaml,
)
from src.visual_frontend import (
    VisualFeatureTracker,
    detect_features_bucketed,
    generate_synthetic_camera_sequence,
    iter_euroc_cam0_frames,
    render_tracking_visualization,
)


def test_kalibr_and_euroc_calibration_loading(tmp_path: Path) -> None:
    kalibr_yaml = tmp_path / "camchain.yaml"
    kalibr_yaml.write_text(
        """cam0:
  camera_model: pinhole
  distortion_model: radtan
  intrinsics: [458.654, 457.296, 367.215, 248.375]
  distortion_coeffs: [-0.2834, 0.0739, 0.00019, 1.76e-5]
  resolution: [752, 480]
  timeshift_cam_imu: 0.0025
  T_cam_imu:
    - [1.0, 0.0, 0.0, 0.01]
    - [0.0, 1.0, 0.0, -0.02]
    - [0.0, 0.0, 1.0, 0.03]
    - [0.0, 0.0, 0.0, 1.0]
""",
        encoding="utf-8",
    )
    calib = load_kalibr_yaml(kalibr_yaml)
    assert calib.intrinsics == (458.654, 457.296, 367.215, 248.375)
    assert calib.timeshift_cam_imu == 0.0025
    assert calib.T_cam_imu.shape == (4, 4)

    norm = calib.undistort_to_normalized(np.array([[367.215, 248.375]]))
    assert norm.shape == (1, 2)
    assert np.allclose(norm[0], [0.0, 0.0], atol=1e-4)


def test_camera_imu_time_alignment() -> None:
    imu_t = np.linspace(10.0, 20.0, 2001)
    cam_t = np.linspace(10.05, 19.95, 200)
    res = check_camera_imu_time_alignment(cam_t, imu_t, timeshift_cam_imu_s=0.0)
    assert res["is_aligned"] is True
    assert res["coverage_ratio"] == 1.0
    assert res["cam_frames_in_imu_range"] == 200


def test_euroc_cam0_loader_and_clahe(tmp_path: Path) -> None:
    cam0_dir = tmp_path / "cam0"
    (cam0_dir / "data").mkdir(parents=True)
    img = np.full((120, 160), 100, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (80, 80), 220, -1)
    cv2.imwrite(str(cam0_dir / "data" / "1000.png"), img)
    cv2.imwrite(str(cam0_dir / "data" / "2000.png"), img)
    (cam0_dir / "data.csv").write_text(
        "#timestamp [ns],filename\n2000000000,2000.png\n1000000000,1000.png\n",
        encoding="utf-8",
    )

    frames = list(iter_euroc_cam0_frames(cam0_dir, apply_clahe=True))
    assert len(frames) == 2
    assert frames[0].timestamp_ns == 1_000_000_000
    assert frames[1].timestamp_ns == 2_000_000_000
    assert frames[0].image.shape == (120, 160)


def test_fast_and_orb_bucketed_detection() -> None:
    frames = generate_synthetic_camera_sequence(num_frames=3)
    pts_fast = detect_features_bucketed(frames[0].image, method="FAST", max_features=80)
    pts_orb = detect_features_bucketed(frames[0].image, method="ORB", max_features=80)
    assert 20 <= len(pts_fast) <= 80
    assert 20 <= len(pts_orb) <= 80


def test_klt_tracker_ransac_and_visualization(tmp_path: Path) -> None:
    calib = euroc_v1_01_default_calibration()
    frames = generate_synthetic_camera_sequence(num_frames=12, shift_px_per_frame=(3.0, 0.5))
    tracker = VisualFeatureTracker(
        detector_method="FAST",
        max_features=100,
        K=calib.K,
    )
    results = [tracker.process_frame(f) for f in frames]
    assert results[0].num_newly_detected > 30
    assert results[-1].num_inliers > 20

    stats = tracker.track_lifetime_stats()
    assert stats["max_lifetime"] >= 5
    assert stats["tracks_ge_3"] > 15

    vis_path = tmp_path / "track_vis.png"
    vis = render_tracking_visualization(frames[-1], results[-1], output_path=vis_path)
    assert vis.ndim == 3
    assert vis_path.exists()
