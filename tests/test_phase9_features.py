"""
Unit tests for Phase 9 modules:
- On-Manifold IMU Pre-integration (src/preintegration.py)
- Multi-Dataset Comparator (src/comparator.py)
- Live UDP Packet Receiver -> MultiPacketFieldGrid & PacketGridLogger (src/pj_bridge_streamer.py)
- EuRoC Ground-Truth Quaternion Tilt Evaluator (src/estimation.py)
- Localhost Web Dashboard HTTP API (src/web_app.py)
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.comparator import compare_datasets
from src.data_loader import generate_synthetic_imu_dataset
from src.estimation import evaluate_attitude_against_euroc_gt, run_attitude_eskf
from src.pj_bridge_streamer import LiveUDPPacketReceiver
from src.preintegration import (
    preintegration_summary_dataframe,
    run_camera_rate_preintegration,
)
from src.telemetry_grid import MultiPacketFieldGrid, PacketGridLogger
from src.web_app import start_server


def test_on_manifold_imu_preintegration() -> None:
    """Verify 20 Hz camera-rate IMU pre-integration kinematics and covariance growth."""
    df = generate_synthetic_imu_dataset(duration_seconds=1.0, sampling_rate_hz=200.0, seed=42)
    intervals = run_camera_rate_preintegration(df, camera_rate_hz=20.0)
    assert len(intervals) >= 18
    summary = preintegration_summary_dataframe(intervals)
    assert "delta_rot_deg" in summary.columns
    assert "pos_sigma_norm" in summary.columns
    assert np.all(summary["pos_sigma_norm"].to_numpy() > 0.0)
    # Orthogonal SO(3) check on first delta_R
    dR = intervals[0].delta_R
    np.testing.assert_allclose(dR.T @ dR, np.eye(3), atol=1e-9)


def test_multi_dataset_comparator(tmp_path: Path) -> None:
    """Verify side-by-side comparison across multiple IMU CSV files."""
    df1 = generate_synthetic_imu_dataset(duration_seconds=2.0, sampling_rate_hz=200.0, seed=1)
    df2 = generate_synthetic_imu_dataset(duration_seconds=2.0, sampling_rate_hz=100.0, seed=2)
    p1 = tmp_path / "imu_200hz.csv"
    p2 = tmp_path / "imu_100hz.csv"
    df1.to_csv(p1, index=False)
    df2.to_csv(p2, index=False)

    comp = compare_datasets([p1, p2], bw_cutoff_hz=6.0)
    assert len(comp) == 2
    assert list(comp["dataset"]) == ["imu_200hz.csv", "imu_100hz.csv"]
    assert pytest.approx(float(comp.loc[0, "rate_hz"]), rel=0.02) == 200.0
    assert pytest.approx(float(comp.loc[1, "rate_hz"]), rel=0.02) == 100.0


def test_live_udp_receiver_feeds_grid_and_logger() -> None:
    """Verify LiveUDPPacketReceiver receives UDP JSON datagrams into Grid & Logger."""
    watch = MultiPacketFieldGrid([("zaman_paketi", "timestamp", "timestamp", "s"), ("ivme_paketi", "ivme_x", "ivme", "m/s^2")])
    logger = PacketGridLogger("ivme_paketi", fields=["ivme_x", "ivme_y", "ivme_z"])
    receiver = LiveUDPPacketReceiver(host="127.0.0.1", port=0, watch_grid=watch, grid_logger=logger)
    bound_port = receiver.start()

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(json.dumps({"packet": "zaman_paketi", "timestamp": 2.5}).encode("utf-8"), ("127.0.0.1", bound_port))
        sock.sendto(json.dumps({"packet": "ivme_paketi", "timestamp": 2.5, "ivme_x": 1.1, "ivme_y": 2.2, "ivme_z": 9.8}).encode("utf-8"), ("127.0.0.1", bound_port))
        sock.close()

        deadline = time.time() + 2.0
        while receiver.received_count < 2 and time.time() < deadline:
            time.sleep(0.02)
    finally:
        receiver.stop()

    assert receiver.received_count == 2
    assert len(logger) == 1
    snap = watch.snapshot_dataframe()
    assert pytest.approx(float(snap.loc[0, "latest_value"])) == 2.5
    assert pytest.approx(float(snap.loc[1, "latest_value"])) == 1.1


def test_euroc_gt_evaluator_synthetic_gt(tmp_path: Path) -> None:
    """Verify EuRoC ground-truth evaluator with exact identity quaternion ground truth."""
    n = 100
    t = np.arange(n, dtype=np.float64) * 0.005
    df = pd.DataFrame(
        {
            "timestamp": t,
            "ax": np.zeros(n),
            "ay": np.zeros(n),
            "az": np.full(n, 9.80665),
            "gx": np.zeros(n),
            "gy": np.zeros(n),
            "gz": np.zeros(n),
        }
    )
    eskf = run_attitude_eskf(df)

    base_ns = 1_403_715_273_000_000_000
    gt_csv = tmp_path / "gt.csv"
    lines = ["#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []"]
    for ti in t:
        ts_ns = base_ns + int(round(ti * 1e9))
        lines.append(f"{ts_ns},0,0,0,1,0,0,0")
    gt_csv.write_text("\n".join(lines), encoding="utf-8")

    res = evaluate_attitude_against_euroc_gt(eskf, gt_csv, imu_start_timestamp_ns=base_ns)
    assert res["matched_samples"] == n
    assert float(res["tilt_rmse_deg"]) < 0.1


def test_web_dashboard_server_endpoints() -> None:
    """Verify localhost Web Dashboard HTML page and JSON APIs respond cleanly."""
    server = start_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "VIO Data Analyzer" in html_body

        with urllib.request.urlopen(base + "/api/datasets", timeout=5) as resp:
            ds_data = json.loads(resp.read().decode("utf-8"))
            assert len(ds_data["datasets"]) >= 1

        req_sim = urllib.request.Request(
            base + "/api/grid/simulate",
            data=json.dumps({"count": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sim, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        with urllib.request.urlopen(base + "/api/grid/state", timeout=5) as resp:
            gstate = json.loads(resp.read().decode("utf-8"))
            assert "ivme_paketi.ivme_x[0]" in gstate["logger_ascii"]
    finally:
        server.shutdown()
        server.server_close()
