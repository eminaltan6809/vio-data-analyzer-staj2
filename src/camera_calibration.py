"""
Camera calibration (Kalibr & EuRoC sensor.yaml) and Camera-IMU time alignment.

Supports:
- Kalibr ``camchain-imucam.yaml`` format (``cam0:`` with ``T_cam_imu``,
  ``timeshift_cam_imu``, ``intrinsics``, ``distortion_coeffs``).
- EuRoC MAV ``mav0/cam0/sensor.yaml`` format (``T_BS``, ``intrinsics``,
  ``distortion_coefficients``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole-radtan camera intrinsics, extrinsics (T_cam_imu), and time offset."""

    camera_model: str
    distortion_model: str
    intrinsics: tuple[float, float, float, float]  # (fx, fy, cx, cy)
    distortion_coeffs: np.ndarray  # shape (4,) or (5,)
    resolution: tuple[int, int]  # (width, height)
    T_cam_imu: np.ndarray  # 4x4 homogeneous transform from IMU to Camera
    timeshift_cam_imu: float = 0.0  # t_imu = t_cam + timeshift_cam_imu

    @property
    def K(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        fx, fy, cx, cy = self.intrinsics
        return np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def undistort_to_normalized(self, pts_uv: np.ndarray) -> np.ndarray:
        """Undistort Nx2 pixel coordinates to Nx2 normalized camera plane coordinates."""
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 1, 2)
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        norm = cv2.undistortPoints(pts, self.K, self.distortion_coeffs)
        return norm.reshape(-1, 2)

    def project_points(self, pts_cam: np.ndarray) -> np.ndarray:
        """Project Nx3 points in camera frame to Nx2 pixel coordinates (pinhole)."""
        pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
        fx, fy, cx, cy = self.intrinsics
        z = np.where(np.abs(pts[:, 2]) < 1e-9, 1e-9, pts[:, 2])
        u = fx * (pts[:, 0] / z) + cx
        v = fy * (pts[:, 1] / z) + cy
        return np.column_stack([u, v])


def euroc_v1_01_default_calibration() -> CameraCalibration:
    """Return standard EuRoC MAV V1_01_easy cam0 calibration parameters."""
    T_BS = np.array(
        [
            [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
            [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
            [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_cam_imu = np.linalg.inv(T_BS)
    return CameraCalibration(
        camera_model="pinhole",
        distortion_model="radtan",
        intrinsics=(458.654, 457.296, 367.215, 248.375),
        distortion_coeffs=np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05], dtype=np.float64),
        resolution=(752, 480),
        T_cam_imu=T_cam_imu,
        timeshift_cam_imu=0.0,
    )


def _parse_T_4x4(raw: Any) -> np.ndarray:
    if isinstance(raw, dict) and "data" in raw:
        arr = np.asarray(raw["data"], dtype=np.float64).reshape(4, 4)
        return arr
    arr = np.asarray(raw, dtype=np.float64).reshape(4, 4)
    return arr


def load_kalibr_yaml(path: str | Path, cam_key: str = "cam0") -> CameraCalibration:
    """Load camera intrinsics, extrinsics, and timeshift from a Kalibr or EuRoC YAML file."""
    yaml_path = Path(path)
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML calibration file: {yaml_path}")

    if cam_key in data and isinstance(data[cam_key], dict):
        node = data[cam_key]
        T_cam_imu = _parse_T_4x4(node["T_cam_imu"])
        dist = np.asarray(node.get("distortion_coeffs", [0, 0, 0, 0]), dtype=np.float64)
        timeshift = float(node.get("timeshift_cam_imu", 0.0))
    else:
        # EuRoC sensor.yaml layout
        node = data
        if "T_cam_imu" in node:
            T_cam_imu = _parse_T_4x4(node["T_cam_imu"])
        elif "T_BS" in node:
            T_cam_imu = np.linalg.inv(_parse_T_4x4(node["T_BS"]))
        else:
            T_cam_imu = np.eye(4, dtype=np.float64)
        dist = np.asarray(
            node.get("distortion_coefficients", node.get("distortion_coeffs", [0, 0, 0, 0])),
            dtype=np.float64,
        )
        timeshift = float(node.get("timeshift_cam_imu", 0.0))

    intr = node["intrinsics"]
    if len(intr) != 4:
        raise ValueError("Expected 4 pinhole intrinsics [fx, fy, cx, cy].")
    res = node.get("resolution", [752, 480])

    return CameraCalibration(
        camera_model=str(node.get("camera_model", "pinhole")),
        distortion_model=str(node.get("distortion_model", "radtan")),
        intrinsics=(float(intr[0]), float(intr[1]), float(intr[2]), float(intr[3])),
        distortion_coeffs=dist,
        resolution=(int(res[0]), int(res[1])),
        T_cam_imu=T_cam_imu,
        timeshift_cam_imu=timeshift,
    )


def check_camera_imu_time_alignment(
    cam_timestamps_s: np.ndarray,
    imu_timestamps_s: np.ndarray,
    timeshift_cam_imu_s: float = 0.0,
) -> dict[str, float | int | bool]:
    """
    Verify temporal overlap and synchronization between camera and IMU streams.

    Applies ``t_cam_aligned = t_cam + timeshift_cam_imu_s``.
    """
    cam_t = np.asarray(cam_timestamps_s, dtype=np.float64) + float(timeshift_cam_imu_s)
    imu_t = np.asarray(imu_timestamps_s, dtype=np.float64)
    if cam_t.size == 0 or imu_t.size == 0:
        raise ValueError("Camera and IMU timestamp arrays must be non-empty.")

    imu_start, imu_end = float(imu_t[0]), float(imu_t[-1])
    cam_start, cam_end = float(cam_t[0]), float(cam_t[-1])
    overlap_start = max(imu_start, cam_start)
    overlap_end = min(imu_end, cam_end)
    in_range = int(np.sum((cam_t >= imu_start) & (cam_t <= imu_end)))
    coverage = in_range / float(cam_t.size)
    cam_dt = float(np.median(np.diff(cam_t))) if cam_t.size > 1 else 0.0
    imu_dt = float(np.median(np.diff(imu_t))) if imu_t.size > 1 else 0.0

    return {
        "cam_frames_total": int(cam_t.size),
        "cam_frames_in_imu_range": in_range,
        "coverage_ratio": float(coverage),
        "overlap_start_s": overlap_start,
        "overlap_end_s": overlap_end,
        "overlap_duration_s": max(0.0, overlap_end - overlap_start),
        "cam_median_dt_s": cam_dt,
        "imu_median_dt_s": imu_dt,
        "timeshift_applied_s": float(timeshift_cam_imu_s),
        "is_aligned": bool(overlap_end > overlap_start and coverage >= 0.90),
    }
