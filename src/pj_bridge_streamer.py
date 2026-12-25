"""
PlotJuggler Live Telemetry Streamer (UDP / JSON) for VIO Data Analyzer.

Streams timestamped IMU (and optional filtered/ESKF) records as JSON packets
over UDP so PlotJuggler 4 (via UDP Server + JSON Parser) can plot live
200 Hz IMU data in real time on both Linux and Windows.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Callable

import pandas as pd


def build_imu_json_packet(row: pd.Series, prefix: str = "imu") -> dict[str, object]:
    """Build a JSON-serializable telemetry packet from an IMU DataFrame row."""
    t = float(row["timestamp"])
    imu_payload: dict[str, float] = {
        "ax": float(row["ax"]),
        "ay": float(row["ay"]),
        "az": float(row["az"]),
        "gx": float(row["gx"]),
        "gy": float(row["gy"]),
        "gz": float(row["gz"]),
    }
    for col in row.index:
        if col not in ("timestamp", "ax", "ay", "az", "gx", "gy", "gz"):
            try:
                imu_payload[str(col)] = float(row[col])
            except (TypeError, ValueError):
                continue

    return {
        "timestamp": t,
        prefix: imu_payload,
    }


def stream_dataframe_udp(
    df: pd.DataFrame,
    host: str = "127.0.0.1",
    port: int = 9870,
    rate_hz: float = 200.0,
    max_packets: int | None = None,
    realtime_pacing: bool = True,
    on_packet: Callable[[bytes], None] | None = None,
) -> int:
    """
    Stream rows of an IMU DataFrame as UDP JSON datagrams.

    Parameters
    ----------
    df : pd.DataFrame
        Validated IMU DataFrame (may also include filtered or attitude columns).
    host : str, default "127.0.0.1"
        Target UDP host.
    port : int, default 9870
        Target UDP port (PlotJuggler default UDP port is 9870).
    rate_hz : float, default 200.0
        Playback rate in Hz when ``realtime_pacing=True``.
    max_packets : int | None, default None
        Optional limit on number of packets to send.
    realtime_pacing : bool, default True
        Sleep between packets to simulate real-time sensor playback.
    on_packet : Callable[[bytes], None] | None, default None
        Optional hook for testing without opening a live network socket.

    Returns
    -------
    int
        Number of JSON packets transmitted.
    """
    if rate_hz <= 0.0:
        raise ValueError("rate_hz must be positive.")

    sub_df = df.iloc[:max_packets] if max_packets is not None else df
    interval = 1.0 / float(rate_hz)
    sent = 0

    sock: socket.socket | None = None
    if on_packet is None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        next_tick = time.perf_counter()
        for _, row in sub_df.iterrows():
            payload = json.dumps(build_imu_json_packet(row)).encode("utf-8")
            if on_packet is not None:
                on_packet(payload)
            elif sock is not None:
                sock.sendto(payload, (host, port))
            sent += 1

            if realtime_pacing:
                next_tick += interval
                sleep_dur = next_tick - time.perf_counter()
                if sleep_dur > 0.0:
                    time.sleep(sleep_dur)
    finally:
        if sock is not None:
            sock.close()

    return sent


class LiveUDPPacketReceiver:
    """
    Background UDP JSON listener that feeds incoming telemetry packets directly
    into ``MultiPacketFieldGrid`` and ``PacketGridLogger`` instances.

    Expected JSON packet format:
    ``{"packet": "ivme_paketi", "timestamp": 1.05, "ivme_x": 0.1, ...}``
    or nested ``{"timestamp": 1.05, "imu": {"ax": ...}}`` (auto-tagged as ``"imu"``).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9870,
        watch_grid: object | None = None,
        grid_logger: object | None = None,
    ) -> None:
        import threading

        self.host = host
        self.port = port
        self.watch_grid = watch_grid
        self.grid_logger = grid_logger
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self.received_count = 0
        self.parse_errors = 0
        self.dropped_packets = 0
        self._last_seq: int | None = None
        self._start_time: float | None = None
        self._last_rx_time: float | None = None

    def process_datagram(self, raw_bytes: bytes) -> bool:
        """Parse one JSON datagram and dispatch it to grid & logger."""
        try:
            obj = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            with self._lock:
                self.parse_errors += 1
            return False
        if not isinstance(obj, dict):
            with self._lock:
                self.parse_errors += 1
            return False

        pkt_name = str(obj.get("packet", "imu"))
        pkt_time = obj.get("timestamp")
        seq = obj.get("seq")
        payload = obj.get("imu", obj) if "imu" in obj and pkt_name == "imu" else obj

        now = time.perf_counter()
        with self._lock:
            if self._start_time is None:
                self._start_time = now
            self._last_rx_time = now
            if isinstance(seq, int):
                if self._last_seq is not None and seq > self._last_seq + 1:
                    self.dropped_packets += seq - self._last_seq - 1
                self._last_seq = seq
            if self.watch_grid is not None:
                self.watch_grid.ingest_packet(pkt_name, payload, packet_time=pkt_time)  # type: ignore[attr-defined]
            if self.grid_logger is not None:
                self.grid_logger.ingest_packet(pkt_name, payload)  # type: ignore[attr-defined]
            self.received_count += 1
        return True

    def get_stats(self) -> dict[str, float | int]:
        """Return thread-safe reception, packet-loss, and throughput statistics."""
        with self._lock:
            elapsed = 0.0
            if self._start_time is not None and self._last_rx_time is not None:
                elapsed = max(0.0, self._last_rx_time - self._start_time)
            rate_hz = (self.received_count / elapsed) if elapsed > 0.0 else 0.0
            return {
                "received_count": self.received_count,
                "dropped_packets": self.dropped_packets,
                "parse_errors": self.parse_errors,
                "elapsed_s": elapsed,
                "effective_rate_hz": rate_hz,
            }

    def start(self, rcvbuf_bytes: int = 1_048_576) -> int:
        """Bind UDP socket with enlarged receive buffer and start listener thread."""
        import threading

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(rcvbuf_bytes))
        except OSError:
            pass
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.2)
        self.port = int(self._sock.getsockname()[1])
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set() and self._sock is not None:
                try:
                    data, _ = self._sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                self.process_datagram(data)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        """Stop the background UDP listener and close the socket."""
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
