"""Faz 1 integration & 200 Hz+ stress tests for PlotJuggler UDP telemetry & grid logger."""

from __future__ import annotations

import json
import socket
import time

import numpy as np
import pandas as pd

from src.pj_bridge_streamer import LiveUDPPacketReceiver, stream_dataframe_udp
from src.telemetry_grid import MultiPacketFieldGrid, PacketGridLogger


def _make_synthetic_imu_df(n: int = 300, rate_hz: float = 200.0) -> pd.DataFrame:
    t = np.arange(n, dtype=float) / rate_hz
    return pd.DataFrame(
        {
            "timestamp": t,
            "ax": np.sin(t) * 0.5,
            "ay": np.cos(t) * 0.5,
            "az": np.full(n, 9.81),
            "gx": np.zeros(n),
            "gy": np.zeros(n),
            "gz": np.full(n, 0.1),
        }
    )


def test_faz1_live_udp_stream_to_grid_and_logger() -> None:
    """Verify real UDP loopback streaming from stream_dataframe_udp into Grid & Logger."""
    grid = MultiPacketFieldGrid(
        [
            ("imu", "ax", "accel_x", "m/s^2"),
            ("imu", "az", "accel_z", "m/s^2"),
        ]
    )
    logger = PacketGridLogger(packet_name="imu", fields=["ax", "ay", "az"], max_rows=200)
    rx = LiveUDPPacketReceiver(host="127.0.0.1", port=0, watch_grid=grid, grid_logger=logger)
    bound_port = rx.start()
    try:
        df = _make_synthetic_imu_df(n=120, rate_hz=200.0)
        sent = stream_dataframe_udp(
            df,
            host="127.0.0.1",
            port=bound_port,
            rate_hz=200.0,
            realtime_pacing=False,
        )
        assert sent == 120

        deadline = time.perf_counter() + 2.0
        while rx.received_count < 120 and time.perf_counter() < deadline:
            time.sleep(0.01)

        stats = rx.get_stats()
        assert stats["received_count"] == 120
        assert stats["parse_errors"] == 0
        assert len(logger.to_dataframe()) == 120
        snap = grid.snapshot_dataframe()
        assert len(snap) == 2
        assert snap.loc[snap["label"] == "accel_z", "latest_value"].iloc[0] == 9.81
    finally:
        rx.stop()


def test_faz1_high_rate_stress_and_bounded_buffer() -> None:
    """Stress test 500-packet 250+ Hz burst and verify bounded ring-buffer & seq tracking."""
    grid = MultiPacketFieldGrid([("imu", "az", "az", "m/s^2")])
    logger = PacketGridLogger(packet_name="imu", fields=["ax", "az"], max_rows=100)
    rx = LiveUDPPacketReceiver(host="127.0.0.1", port=0, watch_grid=grid, grid_logger=logger)
    bound_port = rx.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        total_packets = 500
        for seq in range(total_packets):
            pkt = {
                "packet": "imu",
                "seq": seq,
                "timestamp": seq / 250.0,
                "imu": {"ax": 0.01 * seq, "az": 9.81},
            }
            sock.sendto(json.dumps(pkt).encode("utf-8"), ("127.0.0.1", bound_port))

        deadline = time.perf_counter() + 3.0
        while rx.received_count < total_packets and time.perf_counter() < deadline:
            time.sleep(0.01)

        stats = rx.get_stats()
        assert stats["received_count"] == total_packets
        assert stats["dropped_packets"] == 0
        assert stats["parse_errors"] == 0
        # Bounded ring-buffer must cap stored rows at max_rows=100
        assert len(logger.to_dataframe()) == 100
    finally:
        sock.close()
        rx.stop()
