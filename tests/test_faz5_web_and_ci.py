"""Faz 5 tests: Web UI /api/vio/summary endpoint."""

from __future__ import annotations

import json
import threading
from urllib.request import urlopen

from src.web_app import start_server


def test_web_app_vio_summary_endpoint() -> None:
    server = start_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/vio/summary", timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert "tracking" in data
        assert "trajectory" in data
        assert data["tracking"]["tracks_ge_3"] > 0
        assert data["trajectory"]["is_positive_definite"] is True
        assert len(data["trajectory"]["points_xyz"]) > 5
    finally:
        server.shutdown()
        server.server_close()
