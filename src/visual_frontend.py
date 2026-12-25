"""
Visual Front-End for VIO Data Analyzer (Phase 2).

Provides:
- EuRoC MAV ``cam0`` image stream loader (``timestamp_ns`` + grayscale OpenCV + CLAHE).
- Deterministic synthetic camera sequence generator for testing & verification.
- Grid-bucketed FAST and ORB feature detectors.
- Lucas-Kanade (KLT) optical flow feature tracker with forward-backward check.
- RANSAC-based Fundamental / Essential Matrix outlier rejection.
- Feature track lifetime statistics and visualization rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd


@dataclass
class CameraFrame:
    """Single preprocessed grayscale camera frame."""

    frame_id: int
    timestamp_ns: int
    timestamp_s: float
    image: np.ndarray  # uint8 2D grayscale


@dataclass
class FeatureTrack:
    """Persistent tracked visual feature across multiple frames."""

    feature_id: int
    observations: list[tuple[int, float, float, float]] = field(default_factory=list)
    # Each observation: (frame_id, timestamp_s, u_px, v_px)

    @property
    def lifetime(self) -> int:
        return len(self.observations)


@dataclass
class TrackingFrameResult:
    """Per-frame tracking summary from ``VisualFeatureTracker``."""

    frame_id: int
    timestamp_s: float
    num_tracked: int
    num_inliers: int
    num_outliers_rejected: int
    num_newly_detected: int
    active_feature_ids: list[int]
    active_points_uv: np.ndarray  # Nx2 float32
    prev_points_uv: np.ndarray  # Mx2 float32 (matched before new detections)
    curr_inlier_uv: np.ndarray  # Mx2 float32 (matched inliers)


def load_euroc_cam0_index(cam0_dir: str | Path) -> list[tuple[int, Path]]:
    """Read EuRoC ``mav0/cam0/data.csv`` and return sorted ``(timestamp_ns, image_path)``."""
    base = Path(cam0_dir)
    csv_path = base / "data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"EuRoC cam0 data.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    ts_col = df.columns[0]
    fn_col = df.columns[1]

    records: list[tuple[int, Path]] = []
    for _, row in df.iterrows():
        ts_ns = int(row[ts_col])
        img_path = base / "data" / str(row[fn_col]).strip()
        records.append((ts_ns, img_path))
    records.sort(key=lambda x: x[0])
    return records


def preprocess_gray_frame(image: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """Convert to uint8 grayscale and optionally apply CLAHE contrast normalization."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray


def iter_euroc_cam0_frames(
    cam0_dir: str | Path,
    max_frames: int | None = None,
    apply_clahe: bool = True,
) -> Iterator[CameraFrame]:
    """Yield preprocessed ``CameraFrame`` objects from an EuRoC ``cam0`` directory."""
    index = load_euroc_cam0_index(cam0_dir)
    if max_frames is not None:
        index = index[:max_frames]

    for idx, (ts_ns, img_path) in enumerate(index):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read camera frame: {img_path}")
        proc = preprocess_gray_frame(img, apply_clahe=apply_clahe)
        yield CameraFrame(
            frame_id=idx,
            timestamp_ns=ts_ns,
            timestamp_s=ts_ns * 1e-9,
            image=proc,
        )


def generate_synthetic_camera_sequence(
    num_frames: int = 20,
    width: int = 640,
    height: int = 480,
    rate_hz: float = 20.0,
    shift_px_per_frame: tuple[float, float] = (3.5, 1.0),
    seed: int = 42,
) -> list[CameraFrame]:
    """
    Generate a deterministic textured synthetic image sequence with smooth camera motion.

    Useful for unit tests and visualization without external EuRoC image downloads.
    """
    rng = np.random.default_rng(seed)
    canvas_w = width + int(abs(shift_px_per_frame[0]) * num_frames) + 120
    canvas_h = height + int(abs(shift_px_per_frame[1]) * num_frames) + 120
    canvas = rng.integers(25, 65, size=(canvas_h, canvas_w), dtype=np.uint8)

    # Draw high-contrast corners (squares, circles, checker patches) for FAST/ORB/KLT
    for _ in range(180):
        cx = int(rng.integers(20, canvas_w - 20))
        cy = int(rng.integers(20, canvas_h - 20))
        sz = int(rng.integers(4, 14))
        val = int(rng.integers(180, 250))
        cv2.rectangle(canvas, (cx - sz, cy - sz), (cx + sz, cy + sz), val, -1)
        cv2.circle(canvas, (cx + 2, cy - 2), max(2, sz // 3), 30, -1)

    frames: list[CameraFrame] = []
    dx, dy = shift_px_per_frame
    for i in range(num_frames):
        ox = int(round(30 + max(0.0, dx * i)))
        oy = int(round(30 + max(0.0, dy * i)))
        crop = canvas[oy : oy + height, ox : ox + width].copy()
        ts_ns = int(round((i / rate_hz) * 1e9))
        frames.append(
            CameraFrame(
                frame_id=i,
                timestamp_ns=ts_ns,
                timestamp_s=ts_ns * 1e-9,
                image=crop,
            )
        )
    return frames


def detect_features_bucketed(
    image: np.ndarray,
    method: str = "FAST",
    max_features: int = 150,
    grid_rows: int = 4,
    grid_cols: int = 5,
    fast_threshold: int = 20,
    min_distance_px: float = 12.0,
    existing_points: np.ndarray | None = None,
) -> np.ndarray:
    """
    Detect corners using FAST or ORB with spatial grid bucketing and minimum-distance masking.

    Returns an ``Nx2`` float32 array of ``(u, v)`` pixel coordinates.
    """
    if max_features <= 0:
        return np.empty((0, 2), dtype=np.float32)

    h, w = image.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    if existing_points is not None and len(existing_points) > 0:
        for pt in existing_points:
            cv2.circle(mask, (int(round(pt[0])), int(round(pt[1]))), int(min_distance_px), 0, -1)

    method_upper = method.upper()
    if method_upper == "FAST":
        detector = cv2.FastFeatureDetector_create(threshold=fast_threshold, nonmaxSuppression=True)
        keypoints = detector.detect(image, mask=mask)
    elif method_upper == "ORB":
        detector = cv2.ORB_create(nfeatures=max_features * 3)
        keypoints = detector.detect(image, mask=mask)
    else:
        raise ValueError(f"Unsupported detector method: {method}. Use 'FAST' or 'ORB'.")

    if not keypoints:
        return np.empty((0, 2), dtype=np.float32)

    # Spatial grid bucketing: distribute quota evenly across grid cells
    cell_h = max(1, h / grid_rows)
    cell_w = max(1, w / grid_cols)
    buckets: dict[tuple[int, int], list[cv2.KeyPoint]] = {}
    for kp in keypoints:
        r = min(grid_rows - 1, int(kp.pt[1] / cell_h))
        c = min(grid_cols - 1, int(kp.pt[0] / cell_w))
        buckets.setdefault((r, c), []).append(kp)

    per_cell_quota = max(1, int(np.ceil(max_features / float(grid_rows * grid_cols))))
    selected: list[tuple[float, float]] = []
    min_dist_sq = min_distance_px * min_distance_px

    for cell_kps in buckets.values():
        cell_kps.sort(key=lambda k: k.response, reverse=True)
        taken = 0
        for kp in cell_kps:
            if taken >= per_cell_quota or len(selected) >= max_features:
                break
            u, v = float(kp.pt[0]), float(kp.pt[1])
            if any((u - su) ** 2 + (v - sv) ** 2 < min_dist_sq for su, sv in selected):
                continue
            selected.append((u, v))
            taken += 1

    if not selected:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(selected, dtype=np.float32)


class VisualFeatureTracker:
    """
    Lucas-Kanade (KLT) optical flow tracker with RANSAC outlier rejection and feature replenishment.
    """

    def __init__(
        self,
        detector_method: str = "FAST",
        max_features: int = 150,
        grid_rows: int = 4,
        grid_cols: int = 5,
        min_distance_px: float = 12.0,
        fb_max_error_px: float = 1.5,
        ransac_reproj_thresh_px: float = 1.5,
        K: np.ndarray | None = None,
    ) -> None:
        self.detector_method = detector_method
        self.max_features = max_features
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.min_distance_px = min_distance_px
        self.fb_max_error_px = fb_max_error_px
        self.ransac_reproj_thresh_px = ransac_reproj_thresh_px
        self.K = K

        self._prev_gray: np.ndarray | None = None
        self._active_ids: list[int] = []
        self._active_pts: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self._next_feature_id: int = 0
        self.tracks: dict[int, FeatureTrack] = {}

    def process_frame(self, frame: CameraFrame) -> TrackingFrameResult:
        """Track existing features into ``frame``, reject outliers via RANSAC, and replenish."""
        gray = frame.image
        h, w = gray.shape[:2]

        prev_matched = np.empty((0, 2), dtype=np.float32)
        curr_inliers = np.empty((0, 2), dtype=np.float32)
        outliers_rejected = 0

        if self._prev_gray is not None and len(self._active_pts) > 0:
            p0 = self._active_pts.reshape(-1, 1, 2)
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3
            )
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                gray, self._prev_gray, p1, None, winSize=(21, 21), maxLevel=3
            )

            fb_err = np.linalg.norm(p0 - p0_back, axis=2).reshape(-1)
            pts1 = p1.reshape(-1, 2)
            in_bounds = (
                (pts1[:, 0] >= 0)
                & (pts1[:, 0] < w)
                & (pts1[:, 1] >= 0)
                & (pts1[:, 1] < h)
            )
            valid = (
                (st_fwd.reshape(-1) == 1)
                & (st_bwd.reshape(-1) == 1)
                & (fb_err <= self.fb_max_error_px)
                & in_bounds
            )

            cand_ids = [fid for fid, ok in zip(self._active_ids, valid) if ok]
            cand_prev = self._active_pts[valid]
            cand_curr = pts1[valid]

            # RANSAC Geometric Outlier Rejection
            if len(cand_curr) >= 8:
                if self.K is not None:
                    _, inlier_mask = cv2.findEssentialMat(
                        cand_prev,
                        cand_curr,
                        self.K,
                        method=cv2.RANSAC,
                        prob=0.999,
                        threshold=self.ransac_reproj_thresh_px,
                    )
                else:
                    _, inlier_mask = cv2.findFundamentalMat(
                        cand_prev,
                        cand_curr,
                        method=cv2.FM_RANSAC,
                        ransacReprojThreshold=self.ransac_reproj_thresh_px,
                        confidence=0.999,
                    )
                if inlier_mask is not None:
                    keep = inlier_mask.reshape(-1).astype(bool)
                    outliers_rejected = int(np.sum(~keep))
                    cand_ids = [fid for fid, ok in zip(cand_ids, keep) if ok]
                    cand_prev = cand_prev[keep]
                    cand_curr = cand_curr[keep]

            prev_matched = cand_prev
            curr_inliers = cand_curr
            self._active_ids = cand_ids
            self._active_pts = cand_curr
        else:
            self._active_ids = []
            self._active_pts = np.empty((0, 2), dtype=np.float32)

        num_tracked = len(self._active_ids)

        # Record observations for surviving tracks
        for fid, pt in zip(self._active_ids, self._active_pts):
            self.tracks[fid].observations.append(
                (frame.frame_id, frame.timestamp_s, float(pt[0]), float(pt[1]))
            )

        # Replenish new features up to max_features
        deficit = max(0, self.max_features - len(self._active_ids))
        newly_detected = 0
        if deficit > 0:
            new_pts = detect_features_bucketed(
                gray,
                method=self.detector_method,
                max_features=deficit,
                grid_rows=self.grid_rows,
                grid_cols=self.grid_cols,
                min_distance_px=self.min_distance_px,
                existing_points=self._active_pts,
            )
            if len(new_pts) > 0:
                newly_detected = len(new_pts)
                for pt in new_pts:
                    fid = self._next_feature_id
                    self._next_feature_id += 1
                    self._active_ids.append(fid)
                    self.tracks[fid] = FeatureTrack(
                        feature_id=fid,
                        observations=[(frame.frame_id, frame.timestamp_s, float(pt[0]), float(pt[1]))],
                    )
                if len(self._active_pts) > 0:
                    self._active_pts = np.vstack([self._active_pts, new_pts])
                else:
                    self._active_pts = new_pts

        self._prev_gray = gray
        return TrackingFrameResult(
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            num_tracked=num_tracked,
            num_inliers=len(curr_inliers),
            num_outliers_rejected=outliers_rejected,
            num_newly_detected=newly_detected,
            active_feature_ids=list(self._active_ids),
            active_points_uv=self._active_pts.copy(),
            prev_points_uv=prev_matched,
            curr_inlier_uv=curr_inliers,
        )

    def track_lifetime_stats(self) -> dict[str, float | int]:
        """Compute summary statistics of feature track lifetimes across all observed features."""
        if not self.tracks:
            return {"total_features": 0, "mean_lifetime": 0.0, "max_lifetime": 0, "tracks_ge_3": 0}
        lengths = np.array([t.lifetime for t in self.tracks.values()], dtype=np.int64)
        return {
            "total_features": int(lengths.size),
            "mean_lifetime": float(np.mean(lengths)),
            "max_lifetime": int(np.max(lengths)),
            "tracks_ge_3": int(np.sum(lengths >= 3)),
        }


def render_tracking_visualization(
    frame: CameraFrame,
    result: TrackingFrameResult,
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Draw tracked features and optical flow motion vectors onto an RGB canvas."""
    vis = cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
    for p0, p1 in zip(result.prev_points_uv, result.curr_inlier_uv):
        pt0 = (int(round(p0[0])), int(round(p0[1])))
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        cv2.line(vis, pt0, pt1, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(vis, pt1, 3, (0, 255, 0), -1, cv2.LINE_AA)

    # Newly detected features in blue
    if result.num_newly_detected > 0:
        for pt in result.active_points_uv[-result.num_newly_detected :]:
            cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 3, (255, 160, 0), 1, cv2.LINE_AA)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), vis)
    return vis
