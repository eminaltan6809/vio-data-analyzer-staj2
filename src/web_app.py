"""
Interactive Localhost Web Dashboard for VIO Data Analyzer.

Zero-dependency (stdlib ``ThreadingHTTPServer``) web application providing:
1. Interactive IMU Dataset Analysis & Filter Tuning (MA, Butterworth, Notch)
2. Live Multi-Packet Field Grid (N extensible rows) & Packet Grid Logger
3. Spectral PSD, Overlapping Allan Deviation & Kalibr YAML Export
4. Attitude ESKF, On-Manifold Pre-integration & EuRoC Ground-Truth RMSE
5. Multi-Dataset Batch Comparison & PlotJuggler 4 Presentation Overview

Run with:
    python -m src.web_app --port 8080
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

import numpy as np

from src.allan_variance import analyze_imu_allan_variance, export_kalibr_noise_params
from src.comparator import compare_datasets
from src.data_loader import load_imu_csv, save_synthetic_sample_files
from src.estimation import (
    evaluate_attitude_against_euroc_gt,
    run_attitude_eskf,
    run_complementary_attitude_filter,
    run_strapdown_dead_reckoning,
)
from src.filtering import (
    apply_butterworth_to_imu,
    apply_moving_average_to_imu,
    apply_notch_to_imu,
    compare_raw_and_filtered,
    compute_butterworth_group_delay,
)
from src.imu_analysis import analyze_imu_data
from src.preintegration import (
    preintegration_summary_dataframe,
    run_camera_rate_preintegration,
)
from src.spectral_analysis import (
    analyze_imu_spectrum,
    detect_static_segments,
    recommend_butterworth_cutoff,
)
from src.telemetry_grid import (
    MultiPacketFieldGrid,
    PacketGridLogger,
    simulate_imu_packet_stream,
)
from src.visualization import (
    plot_accelerometer_timeseries,
    plot_allan_deviation,
    plot_attitude_and_drift,
    plot_gt_attitude_error,
    plot_gyroscope_timeseries,
    plot_imu_psd,
    plot_raw_vs_filtered_comparison,
    plot_sampling_intervals,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "plots"


class DashboardState:
    """Thread-safe shared state for the interactive web dashboard."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.watch_grid = MultiPacketFieldGrid(
            [
                ("zaman_paketi", "timestamp", "timestamp", "s"),
                ("ivme_paketi", "ivme_z", "ivme (az)", "m/s^2"),
                ("jiroskop_paketi", "gyro_z", "gyro (gz)", "rad/s"),
            ]
        )
        self.grid_logger = PacketGridLogger(
            packet_name="ivme_paketi",
            fields=["ivme_x", "ivme_y", "ivme_z"],
            max_rows=200,
        )
        self.last_analysis: dict[str, Any] | None = None
        self.uploaded_datasets: dict[str, tuple[str, Path]] = {}

    def available_datasets(self) -> list[dict[str, str]]:
        samples_dir = PROJECT_ROOT / "data" / "samples"
        if not (samples_dir / "synthetic_imu.csv").exists():
            save_synthetic_sample_files(samples_dir)
        candidates = [
            ("synthetic_imu", "Synthetic 200 Hz IMU (10s)", PROJECT_ROOT / "data" / "samples" / "synthetic_imu.csv"),
            ("synthetic_euroc", "Synthetic EuRoC Format (10s)", PROJECT_ROOT / "data" / "samples" / "synthetic_euroc_imu.csv"),
            ("euroc_v1_01", "Real EuRoC MAV V1_01_easy (145.6s, 29k samples)", PROJECT_ROOT / "data" / "raw" / "euroc_V1_01_easy_imu0.csv"),
        ]
        out = [
            {"id": cid, "label": label, "path": str(path)}
            for cid, label, path in candidates
            if path.exists()
        ]
        for uid, (ulabel, upath) in self.uploaded_datasets.items():
            if upath.exists():
                out.append({"id": uid, "label": ulabel, "path": str(upath)})
        return out

    def run_full_analysis(self, params: dict[str, Any]) -> dict[str, Any]:
        datasets = {d["id"]: Path(d["path"]) for d in self.available_datasets()}
        ds_id = str(params.get("dataset_id", "synthetic_imu"))
        csv_path = datasets.get(ds_id, next(iter(datasets.values())))

        ma_w = max(1, int(params.get("ma_window", 11)))
        bw_fc = float(params.get("bw_cutoff_hz", 6.0))
        bw_ord = max(1, min(10, int(params.get("bw_order", 4))))
        notch_hz = float(params.get("notch_hz", 0.0))

        bundle = load_imu_csv(csv_path, dataset_format="auto")
        df = bundle.df
        fs = bundle.report.estimated_sampling_rate_hz
        bw_fc = min(bw_fc, 0.45 * fs)

        imu_res = analyze_imu_data(df)
        spec_res = analyze_imu_spectrum(df, sampling_rate_hz=fs)
        rec_fc = recommend_butterworth_cutoff(spec_res, sampling_rate_hz=fs)
        static_rep = detect_static_segments(df, sampling_rate_hz=fs)
        adev_res = analyze_imu_allan_variance(df, sampling_rate_hz=fs)
        kalibr = export_kalibr_noise_params(adev_res)

        ma_df = apply_moving_average_to_imu(df, window_size=ma_w, mode="centered")
        bw_df = apply_butterworth_to_imu(df, cutoff_hz=bw_fc, sampling_rate_hz=fs, order=bw_ord, zero_phase=True)
        filtered_map = {
            f"Moving Average (w={ma_w})": ma_df,
            f"Butterworth LPF (fc={bw_fc:.1f} Hz, N={bw_ord})": bw_df,
        }
        if 0.0 < notch_hz < 0.48 * fs:
            notch_df = apply_notch_to_imu(df, notch_freq_hz=notch_hz, sampling_rate_hz=fs)
            filtered_map[f"Notch (f0={notch_hz:.1f} Hz)"] = notch_df

        bw_comp = compare_raw_and_filtered(df, bw_df)
        gd = compute_butterworth_group_delay(cutoff_hz=bw_fc, sampling_rate_hz=fs, order=bw_ord)

        strap = run_strapdown_dead_reckoning(df, gyro_bias=static_rep.estimated_gyro_bias)
        comp = run_complementary_attitude_filter(df, alpha=0.98)
        eskf = run_attitude_eskf(
            df,
            gyro_noise_std=float(imu_res.gyroscope_summary["gx"]["high_freq_noise_std"] or 0.015),
        )

        # Camera-rate (20 Hz) On-Manifold Pre-integration
        preint_intervals = run_camera_rate_preintegration(df, camera_rate_hz=20.0)
        preint_df = preintegration_summary_dataframe(preint_intervals).head(25)

        prefix = f"web_{ds_id}_"
        plot_files = {
            "accel": plot_accelerometer_timeseries(df, PLOTS_DIR / f"{prefix}accel.png").name,
            "gyro": plot_gyroscope_timeseries(df, PLOTS_DIR / f"{prefix}gyro.png").name,
            "dt": plot_sampling_intervals(df, PLOTS_DIR / f"{prefix}dt.png").name,
            "filter_accel": plot_raw_vs_filtered_comparison(df, filtered_map, "accelerometer", PLOTS_DIR / f"{prefix}f_accel.png").name,
            "filter_gyro": plot_raw_vs_filtered_comparison(df, filtered_map, "gyroscope", PLOTS_DIR / f"{prefix}f_gyro.png").name,
            "psd": plot_imu_psd(spec_res, PLOTS_DIR / f"{prefix}psd.png").name,
            "allan": plot_allan_deviation(adev_res, PLOTS_DIR / f"{prefix}allan.png").name,
            "eskf": plot_attitude_and_drift(comp, eskf, strap, PLOTS_DIR / f"{prefix}eskf.png").name,
        }

        gt_metrics: dict[str, Any] | None = None
        gt_path = PROJECT_ROOT / "data" / "raw" / "euroc_V1_01_easy_gt.csv"
        if ds_id == "euroc_v1_01" and gt_path.exists():
            eskf_gt = evaluate_attitude_against_euroc_gt(eskf, gt_path, 1403715273262142976)
            comp_gt = evaluate_attitude_against_euroc_gt(comp, gt_path, 1403715273262142976)
            plot_files["gt_err"] = plot_gt_attitude_error(eskf_gt, comp_gt, PLOTS_DIR / f"{prefix}gt_err.png").name
            gt_metrics = {
                "eskf_tilt_rmse_deg": round(float(eskf_gt["tilt_rmse_deg"]), 3),
                "eskf_pitch_rmse_deg": round(float(eskf_gt["pitch_rmse_deg"]), 3),
                "comp_tilt_rmse_deg": round(float(comp_gt["tilt_rmse_deg"]), 3),
                "matched_samples": int(eskf_gt["matched_samples"]),
            }

        s = imu_res.sampling
        result = {
            "dataset_id": ds_id,
            "dataset_name": csv_path.name,
            "kpis": {
                "samples": s.sample_count,
                "duration_s": round(s.duration_seconds, 3),
                "rate_hz": round(s.estimated_rate_hz, 3),
                "jitter_us": round(s.std_dt_seconds * 1e6, 2),
                "gaps": s.detected_gap_count,
                "gravity_norm": round(imu_res.gravity_magnitude_estimate, 4),
                "rec_cutoff_hz": round(rec_fc, 2),
                "causal_delay_ms": round(float(gd["passband_mean_delay_ms"]), 2),
                "strapdown_drift_m": round(strap.final_position_drift_m, 2),
                "static_pct": round(static_rep.static_fraction * 100.0, 1),
            },
            "kalibr_params": kalibr,
            "filter_comparison": bw_comp.reset_index().round(5).to_dict(orient="records"),
            "preintegration_head": preint_df.round(5).to_dict(orient="records"),
            "eskf_bias": [round(b, 5) for b in eskf.final_gyro_bias],
            "gt_metrics": gt_metrics,
            "plots": plot_files,
        }
        with self.lock:
            self.last_analysis = result
        return result


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VIO Data Analyzer</title>
<style>
  :root {
    --bg: #09090b;
    --surface: #111114;
    --surface-2: #18181b;
    --border: #27272a;
    --border-strong: #3f3f46;
    --text: #f4f4f5;
    --muted: #a1a1aa;
    --subtle: #71717a;
    --accent: #3b82f6;
    --ok: #22c55e;
    --warn: #eab308;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    min-height: 100vh;
    font-size: 13px;
    -webkit-font-smoothing: antialiased;
  }

  /* Sidebar */
  aside {
    width: 228px;
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding: 16px 12px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    position: sticky;
    top: 0;
    height: 100vh;
    flex-shrink: 0;
  }
  .brand {
    padding: 4px 8px 10px;
    border-bottom: 1px solid var(--border);
  }
  .brand-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .brand-sub {
    font-size: 11px;
    color: var(--subtle);
    margin-top: 2px;
  }
  .nav { display: flex; flex-direction: column; gap: 2px; }
  .tab-btn {
    text-align: left;
    background: transparent;
    border: none;
    color: var(--muted);
    padding: 8px 10px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
    transition: background 0.12s, color 0.12s;
  }
  .tab-btn:hover { background: var(--surface-2); color: var(--text); }
  .tab-btn.active { background: var(--surface-2); color: var(--text); font-weight: 600; }

  .sidebar-meta {
    margin-top: auto;
    padding: 10px;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--subtle);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .status-line { display: flex; align-items: center; gap: 7px; color: var(--muted); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); }
  .dot.busy { background: var(--warn); }

  /* Main Shell */
  .shell { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  header {
    height: 52px;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .header-title { font-size: 13px; font-weight: 600; color: var(--text); }
  .header-actions { display: flex; align-items: center; gap: 8px; }
  .pill {
    font-size: 11px;
    font-family: var(--mono);
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
  }

  main { max-width: 1280px; width: 100%; margin: 0 auto; padding: 20px 24px 48px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* Toolbar */
  .toolbar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-end;
    margin-bottom: 16px;
  }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field label { font-size: 11px; color: var(--muted); font-weight: 500; }
  input, select {
    height: 34px;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0 10px;
    font-size: 13px;
    outline: none;
  }
  input:focus, select:focus { border-color: var(--border-strong); }

  button {
    height: 34px;
    border-radius: 6px;
    padding: 0 14px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    transition: background 0.12s, border-color 0.12s;
  }
  button.primary {
    background: var(--text);
    color: var(--bg);
    border: 1px solid var(--text);
  }
  button.primary:hover { background: #e4e4e7; }
  button.secondary {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
  }
  button.secondary:hover { border-color: var(--border-strong); background: #222226; }

  /* Unified KPI Strip */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 16px;
    overflow: hidden;
  }
  .kpi {
    padding: 12px 14px;
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }
  .kpi .lbl { font-size: 11px; color: var(--subtle); }
  .kpi .val {
    font-size: 16px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
    color: var(--text);
  }

  /* Cards & Tables */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 16px;
    overflow-x: auto;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
  }
  .card h2 { margin: 0; font-size: 13px; font-weight: 600; color: var(--text); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { color: var(--subtle); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; }
  tr:last-child td { border-bottom: none; }
  tbody tr:hover td { background: rgba(255, 255, 255, 0.02); }

  .plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 14px; }
  .plot-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    cursor: zoom-in;
    transition: border-color 0.12s;
  }
  .plot-card:hover { border-color: var(--border-strong); }
  .plot-card h3 {
    margin: 0 0 8px;
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }
  .plot-card img { width: 100%; border-radius: 4px; background: #fff; display: block; }

  pre {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 12px;
    color: #d4d4d8;
    line-height: 1.55;
    margin: 0;
  }
  code {
    font-family: var(--mono);
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 11.5px;
    color: var(--text);
  }

  .modal { display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.85); z-index: 100; justify-content: center; align-items: center; padding: 24px; }
  .modal.open { display: flex; }
  .modal img { max-width: 95vw; max-height: 90vh; border-radius: 6px; background: #fff; }
  .toast {
    position: fixed; bottom: 20px; right: 20px;
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border-strong);
    padding: 8px 14px; border-radius: 6px; font-size: 12px; font-weight: 500;
    opacity: 0; pointer-events: none; transition: opacity 0.15s; z-index: 120;
  }
  .toast.show { opacity: 1; }

  @media (max-width: 900px) {
    body { flex-direction: column; }
    aside { width: 100%; height: auto; position: static; }
    .plots { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<aside>
  <div class="brand">
    <div class="brand-title">VIO Data Analyzer</div>
    <div class="brand-sub">IMU Telemetry &amp; Estimation</div>
  </div>
  <nav class="nav">
    <button class="tab-btn active" onclick="showTab('overview', 'Analiz & Filtreleme', this)">Analiz &amp; Filtreleme</button>
    <button class="tab-btn" onclick="showTab('grid', 'Multi-Packet Grid & Logger', this)">Telemetry Grid &amp; Logger</button>
    <button class="tab-btn" onclick="showTab('spectral', 'PSD, Allan Variance & Kalibr', this)">PSD &amp; Allan Variance</button>
    <button class="tab-btn" onclick="showTab('eskf', 'ESKF, Pre-integration & Ground-Truth', this)">ESKF &amp; Pre-integration</button>
    <button class="tab-btn" onclick="showTab('compare', 'Çoklu Kıyaslama & PlotJuggler', this)">Kıyaslama &amp; PlotJuggler</button>
  </nav>
  <div class="sidebar-meta">
    <div class="status-line"><span class="dot" id="statusDot"></span><span id="statusText">Hazır</span></div>
    <div>EuRoC · TUM-VI · Standard CSV</div>
  </div>
</aside>

<div class="shell">
  <header>
    <div class="header-title" id="pageTitle">Analiz &amp; Filtreleme</div>
    <div class="header-actions">
      <span class="pill" id="statusBadge">—</span>
      <input type="file" id="csvFileInput" accept=".csv" style="display:none" onchange="uploadCsvFile(this)"/>
      <button class="secondary" onclick="document.getElementById('csvFileInput').click()">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        CSV İçe Aktar
      </button>
    </div>
  </header>

  <main>
    <!-- TAB 1 -->
    <section id="tab-overview" class="tab-panel active">
      <div class="toolbar">
        <div class="field" style="min-width:250px;">
          <label>Veri Seti</label>
          <select id="datasetSelect"></select>
        </div>
        <div class="field">
          <label>Moving Avg (w)</label>
          <input id="maWindow" type="number" value="11" min="1" max="101" style="width:96px"/>
        </div>
        <div class="field">
          <label>Butterworth fc (Hz)</label>
          <input id="bwCutoff" type="number" value="6.0" step="0.5" min="0.5" max="90" style="width:110px"/>
        </div>
        <div class="field">
          <label>Order (N)</label>
          <input id="bwOrder" type="number" value="4" min="1" max="10" style="width:80px"/>
        </div>
        <div class="field">
          <label>Notch (Hz)</label>
          <input id="notchHz" type="number" value="0" step="1" min="0" max="95" style="width:88px"/>
        </div>
        <button class="primary" onclick="runAnalysis()">Analizi Çalıştır</button>
      </div>

      <div class="kpi-strip" id="kpiGrid"></div>

      <div class="card">
        <div class="card-head"><h2>Butterworth LPF — Ham vs. Filtreli Karşılaştırma</h2></div>
        <table id="filterTable"><thead></thead><tbody></tbody></table>
      </div>

      <div class="plots" id="overviewPlots"></div>
    </section>

    <!-- TAB 2 -->
    <section id="tab-grid" class="tab-panel">
      <div class="card">
        <div class="card-head">
          <h2>Multi-Packet Latest-Value Field Grid (N Adet Genişletilebilir)</h2>
          <button class="primary" onclick="simulateGrid()">200 Hz Akış Simüle Et (+25 Paket)</button>
        </div>
        <div class="toolbar" style="margin-bottom:12px;">
          <div class="field"><label>Paket Adı</label><input id="watchPkt" value="ivme_paketi"/></div>
          <div class="field"><label>Alan (Field)</label><input id="watchField" value="ivme_x"/></div>
          <div class="field"><label>Etiket</label><input id="watchLabel" value="ivme_x"/></div>
          <div class="field"><label>Birim</label><input id="watchUnit" value="m/s^2" style="width:85px"/></div>
          <button class="secondary" onclick="addWatchEntry()">Satır Ekle</button>
        </div>
        <table id="watchGridTable"><thead><tr><th>Etiket</th><th>En Güncel Değer</th><th>Birim</th><th>Kaynak</th><th>Güncelleme</th><th></th></tr></thead><tbody></tbody></table>
      </div>

      <div class="card">
        <div class="card-head"><h2>Canlı Sinyal Önizleme (ivme_paketi)</h2></div>
        <svg id="liveSparkline" viewBox="0 0 800 110" style="width:100%;height:110px;background:var(--bg);border:1px solid var(--border);border-radius:6px;"></svg>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Packet Grid Logger (Tek Paketten Çoklu Alan Alt Alta)</h2>
          <div style="display:flex;gap:8px;">
            <button class="secondary" onclick="copyText(document.getElementById('loggerAscii').textContent)">Kopyala</button>
            <button class="secondary" onclick="window.open('/api/grid/logger/csv', '_blank')">CSV İndir</button>
          </div>
        </div>
        <div class="toolbar" style="margin-bottom:12px;">
          <div class="field"><label>Hedef Paket</label><input id="loggerPkt" value="ivme_paketi"/></div>
          <div class="field"><label>Alanlar (virgülle)</label><input id="loggerFields" value="ivme_x, ivme_y, ivme_z" style="min-width:260px"/></div>
          <button class="secondary" onclick="configLogger()">Logger'ı Güncelle</button>
        </div>
        <pre id="loggerAscii">Henüz paket gelmedi...</pre>
      </div>
    </section>

    <!-- TAB 3 -->
    <section id="tab-spectral" class="tab-panel">
      <div class="card">
        <div class="card-head">
          <h2>Kalibr / OpenVINS Gürültü Parametreleri (Allan Deviation)</h2>
          <button class="secondary" onclick="copyText(document.getElementById('kalibrYaml').textContent)">YAML Kopyala</button>
        </div>
        <pre id="kalibrYaml">Analiz bekleniyor...</pre>
      </div>
      <div class="plots" id="spectralPlots"></div>
    </section>

    <!-- TAB 4 -->
    <section id="tab-eskf" class="tab-panel">
      <div class="card" id="gtCard" style="display:none;">
        <div class="card-head"><h2>EuRoC V1_01_easy Ground-Truth Doğrulama</h2></div>
        <div class="kpi-strip" id="gtKpis" style="margin-bottom:0;"></div>
      </div>
      <div class="plots" id="eskfPlots"></div>
      <div class="card" style="margin-top:16px;">
        <div class="card-head">
          <h2>Staj 2: MSCKF 3B Yörünge &amp; Görsel Öznitelik Takibi Özeti</h2>
          <button class="primary" onclick="loadVioSummary()">VIO / MSCKF Demo Çalıştır</button>
        </div>
        <div class="kpi-strip" id="vioKpis" style="margin-bottom:10px;"></div>
        <svg id="vioTrajSvg" viewBox="0 0 600 220" style="width:100%;height:220px;background:#0b1220;border-radius:8px;border:1px solid #1e293b;"></svg>
      </div>
      <div class="card" style="margin-top:16px;">
        <div class="card-head"><h2>20 Hz On-Manifold IMU Pre-integration (İlk 25 Aralık)</h2></div>
        <table id="preintTable"><thead></thead><tbody></tbody></table>
      </div>
    </section>

    <!-- TAB 5 -->
    <section id="tab-compare" class="tab-panel">
      <div class="card">
        <div class="card-head">
          <h2>Çoklu Veri Seti Karşılaştırması</h2>
          <button class="primary" onclick="loadComparison()">Veri Setlerini Kıyasla</button>
        </div>
        <table id="compareTable"><thead></thead><tbody></tbody></table>
      </div>
      <div class="card">
        <div class="card-head"><h2>PlotJuggler 4 &amp; Linux Entegrasyonu</h2></div>
        <table style="margin-top:4px;">
          <tbody>
            <tr><td><b>Canlı UDP JSON Stream</b></td><td><code>python -m src.main --stream-udp</code> (Port 9870)</td></tr>
            <tr><td><b>Python Transform Script</b></td><td><code>scripts/pj_transforms/</code> (<code># pj-script: python</code>)</td></tr>
            <tr><td><b>Native C++ Toolbox (Linux)</b></td><td><code>extensions/plotjuggler_telemetry_grid/build_linux.sh</code></td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>
</div>

<div class="modal" id="imgModal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="Plot"/>
</div>
<div class="toast" id="toast">Kopyalandı</div>

<script>
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2000);
}

async function copyText(txt) {
  await navigator.clipboard.writeText(txt);
  showToast('Panoya kopyalandı');
}

function openModal(src) {
  document.getElementById('modalImg').src = src;
  document.getElementById('imgModal').classList.add('open');
}

function showTab(id, title, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (title) document.getElementById('pageTitle').textContent = title;
}

async function init() {
  const res = await fetch('/api/datasets');
  const data = await res.json();
  const sel = document.getElementById('datasetSelect');
  sel.innerHTML = data.datasets.map(d => `<option value="${d.id}">${d.label}</option>`).join('');
  await refreshGrid();
  await runAnalysis();
}

async function uploadCsvFile(input) {
  const file = input.files[0];
  if (!file) return;
  const text = await file.text();
  const res = await fetch('/api/upload', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ filename: file.name, content: text })
  });
  const d = await res.json();
  if (d.error) { showToast('Hata: ' + d.error); return; }
  const sel = document.getElementById('datasetSelect');
  const opt = document.createElement('option');
  opt.value = d.dataset_id;
  opt.textContent = d.label;
  sel.appendChild(opt);
  sel.value = d.dataset_id;
  showToast(file.name + ' içe aktarıldı');
  await runAnalysis();
}

async function runAnalysis() {
  const badge = document.getElementById('statusBadge');
  const dot = document.getElementById('statusDot');
  const stxt = document.getElementById('statusText');
  badge.textContent = 'Hesaplanıyor...';
  dot.classList.add('busy');
  stxt.textContent = 'Hesaplanıyor...';

  const payload = {
    dataset_id: document.getElementById('datasetSelect').value,
    ma_window: Number(document.getElementById('maWindow').value),
    bw_cutoff_hz: Number(document.getElementById('bwCutoff').value),
    bw_order: Number(document.getElementById('bwOrder').value),
    notch_hz: Number(document.getElementById('notchHz').value),
  };
  const res = await fetch('/api/analyze', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
  const d = await res.json();
  renderAnalysis(d);
  badge.textContent = d.dataset_name;
  dot.classList.remove('busy');
  stxt.textContent = 'Hazır';
}

function renderAnalysis(d) {
  const k = d.kpis;
  const kpiItems = [
    ['Örnek', k.samples],
    ['Süre', k.duration_s + ' s'],
    ['Frekans', k.rate_hz + ' Hz'],
    ['Jitter (σ)', k.jitter_us + ' µs'],
    ['Kayıp', k.gaps],
    ['|g| Ort.', k.gravity_norm + ' m/s²'],
    ['Önerilen fc', k.rec_cutoff_hz + ' Hz'],
    ['Gecikme', k.causal_delay_ms + ' ms'],
    ['IMU Drift', k.strapdown_drift_m + ' m'],
  ];
  document.getElementById('kpiGrid').innerHTML = kpiItems.map(([l,v]) =>
    `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div></div>`
  ).join('');

  renderTable('filterTable', d.filter_comparison);
  renderTable('preintTable', d.preintegration_head);

  const ts = Date.now();
  const plotHtml = (key, title) => {
    if (!d.plots[key]) return '';
    const src = `/plots/${d.plots[key]}?t=${ts}`;
    return `<div class="plot-card" onclick="openModal('${src}')"><h3><span>${title}</span><span>Büyüt</span></h3><img src="${src}"/></div>`;
  };
  document.getElementById('overviewPlots').innerHTML =
    plotHtml('filter_accel', 'İvmeölçer: Ham vs. Filtreli') +
    plotHtml('filter_gyro', 'Jiroskop: Ham vs. Filtreli') +
    plotHtml('accel', 'İvmeölçer Zaman Serisi') +
    plotHtml('dt', 'Örnekleme Aralığı (Δt)');

  document.getElementById('spectralPlots').innerHTML =
    plotHtml('psd', 'Welch Güç Spektral Yoğunluğu (PSD)') +
    plotHtml('allan', 'Overlapping Allan Deviation (ADEV)');

  const kp = d.kalibr_params;
  document.getElementById('kalibrYaml').textContent =
`# Kalibr / OpenVINS IMU Noise Parameters (${d.dataset_name})
gyroscope_noise_density:     ${kp.gyroscope_noise_density.toExponential(6)}  # rad/s/sqrt(Hz)
gyroscope_random_walk:       ${kp.gyroscope_random_walk.toExponential(6)}  # rad/s^2/sqrt(Hz)
accelerometer_noise_density: ${kp.accelerometer_noise_density.toExponential(6)}  # m/s^2/sqrt(Hz)
accelerometer_random_walk:   ${kp.accelerometer_random_walk.toExponential(6)}  # m/s^3/sqrt(Hz)`;

  const gtCard = document.getElementById('gtCard');
  if (d.gt_metrics) {
    gtCard.style.display = 'block';
    document.getElementById('gtKpis').innerHTML = [
      ['ESKF Tilt RMSE', d.gt_metrics.eskf_tilt_rmse_deg + '°'],
      ['ESKF Pitch RMSE', d.gt_metrics.eskf_pitch_rmse_deg + '°'],
      ['Complementary Tilt RMSE', d.gt_metrics.comp_tilt_rmse_deg + '°'],
      ['Eşleşen Örnek', d.gt_metrics.matched_samples],
    ].map(([l,v]) => `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div></div>`).join('');
  } else {
    gtCard.style.display = 'none';
  }
  document.getElementById('eskfPlots').innerHTML =
    plotHtml('eskf', 'Attitude ESKF vs. Complementary & Strapdown Drift') +
    plotHtml('gt_err', 'EuRoC V1_01_easy Ground-Truth 3D Tilt Hatası');
}

function renderTable(tableId, rows) {
  const tbl = document.getElementById(tableId);
  if (!rows || rows.length === 0) { tbl.querySelector('thead').innerHTML = ''; tbl.querySelector('tbody').innerHTML = ''; return; }
  const cols = Object.keys(rows[0]);
  tbl.querySelector('thead').innerHTML = '<tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr>';
  tbl.querySelector('tbody').innerHTML = rows.map(r => '<tr>' + cols.map(c => `<td>${r[c]}</td>`).join('') + '</tr>').join('');
}

function drawSparkline(values) {
  const svg = document.getElementById('liveSparkline');
  if (!values || values.length < 2) {
    svg.innerHTML = '<text x="16" y="60" fill="#71717a" font-size="12">Canlı akış için "200 Hz Akış Simüle Et" butonuna basın.</text>';
    return;
  }
  const minV = Math.min(...values), maxV = Math.max(...values);
  const span = (maxV - minV) || 1.0;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * 780 + 10;
    const y = 96 - ((v - minV) / span) * 76;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  svg.innerHTML = `
    <polyline fill="none" stroke="#3b82f6" stroke-width="1.75" points="${pts}"/>
    <text x="12" y="16" fill="#a1a1aa" font-family="monospace" font-size="11">min=${minV.toFixed(3)}  max=${maxV.toFixed(3)}  last=${values[values.length-1].toFixed(3)}</text>
  `;
}

async function refreshGrid() {
  const res = await fetch('/api/grid/state');
  const d = await res.json();
  const tbody = document.querySelector('#watchGridTable tbody');
  tbody.innerHTML = d.watch_entries.map((e, idx) => `
    <tr>
      <td><b>${e.label}</b></td>
      <td><code>${e.latest_value === null ? 'waiting' : Number(e.latest_value).toFixed(6)}</code></td>
      <td>${e.unit}</td>
      <td style="color:var(--muted)">${e.packet}.${e.field}</td>
      <td>${e.updates}</td>
      <td style="text-align:right"><button class="secondary" style="height:26px;padding:0 10px;" onclick="removeWatch(${idx})">Sil</button></td>
    </tr>`).join('');
  document.getElementById('loggerAscii').textContent = d.logger_ascii;
  drawSparkline(d.sparkline_values || []);
}

async function addWatchEntry() {
  await fetch('/api/grid/watch/add', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({
    packet: document.getElementById('watchPkt').value,
    field: document.getElementById('watchField').value,
    label: document.getElementById('watchLabel').value,
    unit: document.getElementById('watchUnit').value,
  })});
  await refreshGrid();
  showToast('Satır eklendi');
}

async function removeWatch(idx) {
  await fetch('/api/grid/watch/remove', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ index: idx }) });
  await refreshGrid();
}

async function configLogger() {
  const fields = document.getElementById('loggerFields').value.split(',').map(s => s.trim()).filter(Boolean);
  await fetch('/api/grid/logger/config', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({
    packet: document.getElementById('loggerPkt').value,
    fields: fields,
  })});
  await refreshGrid();
  showToast('Logger güncellendi');
}

async function simulateGrid() {
  await fetch('/api/grid/simulate', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ count: 25 }) });
  await refreshGrid();
  showToast('+25 paket eklendi');
}

async function loadComparison() {
  const res = await fetch('/api/compare');
  const d = await res.json();
  renderTable('compareTable', d.rows);
}

async function loadVioSummary() {
  const res = await fetch('/api/vio/summary');
  const d = await res.json();
  const kpiEl = document.getElementById('vioKpis');
  kpiEl.innerHTML =
    `<div class="kpi"><div class="k">ATE RMSE</div><div class="v">${d.trajectory.ate_rmse_m.toFixed(4)} m</div></div>` +
    `<div class="kpi"><div class="k">Ortalama NEES</div><div class="v">${d.trajectory.mean_nees.toFixed(2)}</div></div>` +
    `<div class="kpi"><div class="k">KLT İz (≥3 Kare)</div><div class="v">${d.tracking.tracks_ge_3}</div></div>` +
    `<div class="kpi"><div class="k">Maks İz Ömrü</div><div class="v">${d.tracking.max_lifetime}</div></div>` +
    `<div class="kpi"><div class="k">Kovaryans PD</div><div class="v">${d.trajectory.is_positive_definite ? 'Evet' : 'Hayır'}</div></div>`;

  const svg = document.getElementById('vioTrajSvg');
  const pts = d.trajectory.points_xyz || [];
  const gt = d.trajectory.gt_points_xyz || [];
  if (pts.length < 2) { svg.innerHTML = ''; return; }
  const all = pts.concat(gt);
  const xs = all.map(p => p[0]);
  const ys = all.map(p => p[1] + 0.35 * p[2]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys) || 1;
  const dx = Math.max(1e-3, maxX - minX), dy = Math.max(1e-3, maxY - minY);
  const toSvg = (p) => {
    const x = 30 + ((p[0] - minX) / dx) * 540;
    const y = 190 - (((p[1] + 0.35 * p[2]) - minY) / dy) * 160;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  };
  svg.innerHTML =
    `<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,4" points="${gt.map(toSvg).join(' ')}"/>` +
    `<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts.map(toSvg).join(' ')}"/>` +
    `<text x="16" y="20" fill="#94a3b8" font-size="11">--- Ground Truth   — MSCKF 3D Projeksiyon (X vs Y+0.35Z)</text>`;
}

init();
</script>
</body>
</html>
"""


def create_request_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    class VIORequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/datasets":
                self._send_json({"datasets": state.available_datasets()})
                return

            if path == "/api/compare":
                ds_paths = [d["path"] for d in state.available_datasets()]
                df_comp = compare_datasets(ds_paths)
                self._send_json({"rows": df_comp.to_dict(orient="records")})
                return

            if path == "/api/vio/summary":
                import pandas as pd
                from src.camera_calibration import euroc_v1_01_default_calibration
                from src.msckf import ImuNominalState, run_msckf_pipeline
                from src.trajectory_evaluation import evaluate_trajectory
                from src.visual_frontend import VisualFeatureTracker, generate_synthetic_camera_sequence

                calib = euroc_v1_01_default_calibration()
                frames = generate_synthetic_camera_sequence(num_frames=10, shift_px_per_frame=(3.0, 0.5))
                tracker = VisualFeatureTracker(detector_method="FAST", max_features=80, K=calib.K)
                inliers_per_frame = [tracker.process_frame(f).num_inliers for f in frames]
                track_stats = tracker.track_lifetime_stats()

                # Compact MSCKF 3D trajectory demo
                dt_imu = 0.005
                n_imu = 200
                imu_t = np.arange(n_imu, dtype=np.float64) * dt_imu
                v_true = np.array([0.4, 0.1, 0.05], dtype=np.float64)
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
                rng = np.random.default_rng(11)
                landmarks = rng.uniform(low=[-1.0, -1.0, 3.0], high=[2.0, 1.5, 6.0], size=(20, 3))
                T_ic = np.linalg.inv(calib.T_cam_imu)
                R_ic, p_ic = T_ic[:3, :3], T_ic[:3, 3]
                cam_obs = []
                for fid_cam in range(1, 19):
                    t_c = fid_cam * 0.05
                    p_wc = v_true * t_c + p_ic
                    feat_map = {}
                    for lid, lm in enumerate(landmarks):
                        if fid_cam > 8 and lid % 2 == 0:
                            continue
                        p_c = R_ic.T @ (lm - p_wc)
                        if p_c[2] > 0.5:
                            feat_map[lid] = np.array([p_c[0] / p_c[2], p_c[1] / p_c[2]])
                    cam_obs.append((fid_cam, t_c, feat_map))

                msckf_res = run_msckf_pipeline(
                    imu_df=imu_df,
                    calibration=calib,
                    camera_observations_by_frame=cam_obs,
                    initial_state=ImuNominalState(
                        timestamp_s=0.0,
                        R_wi=np.eye(3),
                        v_w=v_true.copy(),
                        p_w=np.zeros(3),
                        bg=np.zeros(3),
                        ba=np.zeros(3),
                    ),
                    max_clones=8,
                )
                gt_pos = msckf_res.timestamps[:, None] * v_true[None, :]
                gt_rot = np.repeat(np.eye(3)[None, :, :], len(msckf_res.timestamps), axis=0)
                metrics, aligned_pos, _ = evaluate_trajectory(
                    msckf_res.positions,
                    msckf_res.rotations,
                    gt_pos,
                    gt_rot,
                    cov_pos=msckf_res.covariances_pos,
                    rpe_delta_steps=3,
                    align_se3=False,
                )
                self._send_json(
                    {
                        "tracking": {
                            **track_stats,
                            "per_frame_inliers": inliers_per_frame,
                        },
                        "trajectory": {
                            "points_xyz": aligned_pos.tolist(),
                            "gt_points_xyz": gt_pos.tolist(),
                            "ate_rmse_m": metrics.ate_rmse_m,
                            "mean_nees": metrics.mean_nees,
                            "is_positive_definite": msckf_res.is_positive_definite,
                        },
                    }
                )
                return

            if path == "/api/grid/state":
                with state.lock:
                    watch_rows = state.watch_grid.snapshot_dataframe().replace({np.nan: None}).to_dict(orient="records")
                    logger_txt = state.grid_logger.render_ascii(max_display_rows=20)
                    logger_df = state.grid_logger.to_dataframe()
                    spark_vals: list[float] = []
                    if not logger_df.empty and len(logger_df.columns) >= 2:
                        first_col = logger_df.columns[1]
                        spark_vals = [float(v) for v in logger_df[first_col].dropna().tail(80).tolist()]
                self._send_json(
                    {
                        "watch_entries": watch_rows,
                        "logger_ascii": logger_txt,
                        "sparkline_values": spark_vals,
                    }
                )
                return

            if path == "/api/grid/logger/csv":
                with state.lock:
                    csv_bytes = state.grid_logger.to_dataframe().to_csv(index=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", "attachment; filename=grid_logger.csv")
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
                return

            if path.startswith("/plots/"):
                fname = Path(path.replace("/plots/", "")).name
                img_path = PLOTS_DIR / fname
                if img_path.exists() and img_path.is_file():
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            body = self._read_json_body()

            if path == "/api/analyze":
                try:
                    res = state.run_full_analysis(body)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/upload":
                try:
                    fname = Path(str(body.get("filename", "uploaded.csv"))).name
                    content = str(body.get("content", ""))
                    if not content.strip():
                        raise ValueError("Uploaded CSV file is empty.")
                    upload_dir = PROJECT_ROOT / "data" / "raw" / "uploads"
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    dest = upload_dir / fname
                    dest.write_text(content, encoding="utf-8")
                    # Validate schema immediately
                    load_imu_csv(dest, dataset_format="auto")
                    ds_id = f"upload_{len(state.uploaded_datasets) + 1}"
                    label = f"Uploaded: {fname}"
                    with state.lock:
                        state.uploaded_datasets[ds_id] = (label, dest)
                    self._send_json({"ok": True, "dataset_id": ds_id, "label": label})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/grid/watch/add":
                with state.lock:
                    state.watch_grid.add_entry(
                        packet_name=str(body.get("packet", "")),
                        field_path=str(body.get("field", "")),
                        label=str(body.get("label", "")),
                        unit=str(body.get("unit", "")),
                    )
                self._send_json({"ok": True})
                return

            if path == "/api/grid/watch/remove":
                with state.lock:
                    ok = state.watch_grid.remove_entry(int(body.get("index", -1)))
                self._send_json({"ok": ok})
                return

            if path == "/api/grid/logger/config":
                with state.lock:
                    state.grid_logger = PacketGridLogger(
                        packet_name=str(body.get("packet", "ivme_paketi")),
                        fields=body.get("fields", ["ivme_x"]),
                        max_rows=200,
                    )
                self._send_json({"ok": True})
                return

            if path == "/api/grid/ingest":
                pkt = str(body.get("packet", "imu"))
                payload = body.get("payload", {})
                with state.lock:
                    state.watch_grid.ingest_packet(pkt, payload, packet_time=payload.get("timestamp"))
                    state.grid_logger.ingest_packet(pkt, payload)
                self._send_json({"ok": True})
                return

            if path == "/api/grid/simulate":
                count = max(1, min(200, int(body.get("count", 20))))
                ds = state.available_datasets()[0]["path"]
                df = load_imu_csv(ds).df
                packets = simulate_imu_packet_stream(df, max_samples=count)
                with state.lock:
                    for pkt, payload in packets:
                        state.watch_grid.ingest_packet(pkt, payload, packet_time=payload.get("timestamp"))
                        state.grid_logger.ingest_packet(pkt, payload)
                self._send_json({"ok": True, "ingested_packets": len(packets)})
                return

            self._send_json({"error": "Not found"}, status=404)

    return VIORequestHandler


def start_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    state = DashboardState()
    server = ThreadingHTTPServer((host, port), create_request_handler(state))
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="VIO Data Analyzer Interactive Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    server = start_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    print(f"[OK] VIO Data Analyzer Web Dashboard running at: http://{args.host}:{actual_port}")
    print("     Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
