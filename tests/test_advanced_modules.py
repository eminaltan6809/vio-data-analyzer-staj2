"""
Unit tests for Phase 8+ advanced modules:
- Spectral PSD & Static Segment Detection (src/spectral_analysis.py)
- Overlapping Allan Deviation & Kalibr parameter export (src/allan_variance.py)
- Notch, Median & Butterworth Group Delay (src/filtering.py)
- Strapdown Dead-Reckoning, Complementary Filter & Attitude ESKF (src/estimation.py)
- Multi-Packet Field Grid & Packet Grid Logger (src/telemetry_grid.py)
- PlotJuggler UDP/JSON Streamer (src/pj_bridge_streamer.py)
- TUM-VI & JSONL Data Loading (src/data_loader.py)
- Self-Contained HTML Engineering Report (src/report_generator.py)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.allan_variance import analyze_imu_allan_variance, compute_allan_deviation, export_kalibr_noise_params
from src.data_loader import generate_synthetic_imu_dataset, load_imu_csv, load_imu_jsonl
from src.estimation import (
    run_attitude_eskf,
    run_complementary_attitude_filter,
    run_strapdown_dead_reckoning,
)
from src.filtering import (
    FilterConfigurationError,
    apply_median_to_imu,
    apply_notch_to_imu,
    butterworth_lowpass_filter,
    compute_butterworth_group_delay,
    estimate_causal_lag_ms,
    median_filter_signal,
    notch_filter,
)
from src.pj_bridge_streamer import stream_dataframe_udp
from src.report_generator import generate_html_report
from src.spectral_analysis import (
    analyze_imu_spectrum,
    compute_axis_psd,
    detect_static_segments,
    recommend_butterworth_cutoff,
)
from src.telemetry_grid import (
    MultiPacketFieldGrid,
    PacketGridLogger,
    simulate_imu_packet_stream,
)


def test_spectral_psd_peak_detection_and_static_segments() -> None:
    """Verify PSD detects an injected 45 Hz tone and static detector finds rest periods."""
    fs = 200.0
    t = np.arange(0, 2000, dtype=np.float64) / fs
    sig = 0.2 * np.sin(2.0 * np.pi * 1.0 * t) + 0.8 * np.sin(2.0 * np.pi * 45.0 * t)
    psd_res = compute_axis_psd(sig, sampling_rate_hz=fs, axis_name="ax", unit="m/s^2")
    peak_freqs = [p.frequency_hz for p in psd_res.dominant_peaks]
    assert any(abs(f - 45.0) < 1.5 for f in peak_freqs)

    df = generate_synthetic_imu_dataset(duration_seconds=5.0, sampling_rate_hz=fs, seed=42)
    spec = analyze_imu_spectrum(df, sampling_rate_hz=fs)
    cutoff = recommend_butterworth_cutoff(spec, sampling_rate_hz=fs)
    assert 4.0 <= cutoff <= 40.0

    # Create a dataset with first 2 seconds stationary
    static_df = df.copy()
    static_df.loc[:400, ["gx", "gy", "gz"]] = 0.002
    static_df.loc[:400, ["ax", "ay"]] = 0.0
    static_df.loc[:400, "az"] = 9.80665
    report = detect_static_segments(static_df, sampling_rate_hz=fs)
    assert report.static_sample_count >= 350
    assert abs(report.estimated_initial_roll_deg) < 2.0
    assert abs(report.estimated_initial_pitch_deg) < 2.0


def test_allan_deviation_white_noise_recovery() -> None:
    """Verify Overlapping Allan Deviation recovers white noise density at tau=1s."""
    fs = 200.0
    rng = np.random.default_rng(7)
    # Continuous white noise density N = 0.01 -> discrete std = N * sqrt(fs)
    true_n = 0.01
    discrete_sigma = true_n * np.sqrt(fs)
    samples = rng.normal(0.0, discrete_sigma, size=20000)

    adev_res = compute_allan_deviation(samples, sampling_rate_hz=fs, axis_name="gx", unit="rad/s")
    assert adev_res.taus_s.size >= 10
    assert pytest.approx(adev_res.white_noise_n, rel=0.2) == true_n
    assert adev_res.bias_instability_b > 0.0

    df = generate_synthetic_imu_dataset(duration_seconds=5.0, sampling_rate_hz=fs, seed=42)
    imu_adev = analyze_imu_allan_variance(df, sampling_rate_hz=fs)
    kalibr = export_kalibr_noise_params(imu_adev)
    assert kalibr["gyroscope_noise_density"] > 0.0
    assert kalibr["accelerometer_noise_density"] > 0.0


def test_notch_median_and_group_delay_filters() -> None:
    """Verify notch attenuation, median spike rejection, and causal group delay."""
    fs = 200.0
    t = np.arange(0, 1000, dtype=np.float64) / fs
    clean = np.sin(2.0 * np.pi * 1.5 * t)
    hum = 1.0 * np.sin(2.0 * np.pi * 60.0 * t)
    notched = notch_filter(clean + hum, notch_freq_hz=60.0, sampling_rate_hz=fs, quality_factor=25.0)
    err = float(np.sqrt(np.mean((notched[50:-50] - clean[50:-50]) ** 2)))
    assert err < 0.08

    with pytest.raises(FilterConfigurationError, match="notch_freq_hz"):
        notch_filter(clean, notch_freq_hz=110.0, sampling_rate_hz=fs)

    spiky = clean.copy()
    spiky[250] = 50.0
    med = median_filter_signal(spiky, kernel_size=5)
    assert abs(med[250] - clean[250]) < 0.1

    with pytest.raises(FilterConfigurationError, match="odd integer"):
        median_filter_signal(spiky, kernel_size=4)

    df = generate_synthetic_imu_dataset(duration_seconds=2.0, sampling_rate_hz=fs, seed=42)
    assert len(apply_notch_to_imu(df, notch_freq_hz=50.0, sampling_rate_hz=fs)) == len(df)
    assert len(apply_median_to_imu(df, kernel_size=3)) == len(df)

    gd = compute_butterworth_group_delay(cutoff_hz=6.0, sampling_rate_hz=fs, order=4)
    assert gd["passband_mean_delay_ms"] > 10.0

    sig_zero = butterworth_lowpass_filter(df["ax"].to_numpy(), cutoff_hz=6.0, sampling_rate_hz=fs, zero_phase=True)
    sig_causal = butterworth_lowpass_filter(df["ax"].to_numpy(), cutoff_hz=6.0, sampling_rate_hz=fs, zero_phase=False)
    lag_ms = estimate_causal_lag_ms(sig_zero, sig_causal, sampling_rate_hz=fs)
    assert lag_ms > 0.0


def test_strapdown_complementary_and_attitude_eskf() -> None:
    """Verify strapdown dead-reckoning drift and Attitude ESKF bias convergence."""
    fs = 200.0
    n = 1000
    t = np.arange(n, dtype=np.float64) / fs
    true_bias_x = 0.02
    # Stationary tilted IMU with constant gyro bias
    df = pd.DataFrame(
        {
            "timestamp": t,
            "ax": np.zeros(n),
            "ay": np.zeros(n),
            "az": np.full(n, 9.80665),
            "gx": np.full(n, true_bias_x),
            "gy": np.zeros(n),
            "gz": np.zeros(n),
        }
    )

    strap = run_strapdown_dead_reckoning(df)
    assert strap.final_position_drift_m > 1.0  # Uncompensated gyro bias causes drift

    comp = run_complementary_attitude_filter(df, alpha=0.98)
    assert abs(comp.roll_deg[-1]) < 2.0

    eskf = run_attitude_eskf(df, gyro_noise_std=0.01, gyro_bias_rw_std=0.005, accel_meas_std=0.1)
    assert abs(eskf.roll_deg[-1]) < 1.0
    assert abs(eskf.final_gyro_bias[0] - true_bias_x) < 0.01


def test_multi_packet_field_grid_and_grid_logger(tmp_path: Path) -> None:
    """Verify N-row MultiPacketFieldGrid and multi-field PacketGridLogger."""
    grid = MultiPacketFieldGrid()
    grid.add_entry("zaman_paketi", "timestamp", label="timestamp", unit="s")
    grid.add_entry("ivme_paketi", "ivme_z", label="ivme", unit="m/s^2")
    grid.add_entry("jiroskop_paketi", "gyro_x", label="gyro_x", unit="rad/s")
    assert len(grid.entries) == 3

    grid.ingest_packet("zaman_paketi", {"timestamp": 1.25}, packet_time=1.25)
    grid.ingest_packet("ivme_paketi", {"ivme_z": 9.81, "ivme_x": 0.12}, packet_time=1.25)
    ascii_grid = grid.render_ascii()
    assert "timestamp" in ascii_grid
    assert "1.250000" in ascii_grid
    assert "9.810000" in ascii_grid

    assert grid.remove_entry("gyro_x") is True
    assert len(grid.entries) == 2

    logger = PacketGridLogger("ivme_paketi", fields=["ivme_x", "ivme_y", "ivme_z"])
    assert logger.ingest_packet("zaman_paketi", {"timestamp": 1.0}) is False
    assert logger.ingest_packet("ivme_paketi", {"ivme_x": 0.1, "ivme_y": 0.2, "ivme_z": 9.8}) is True
    assert logger.ingest_packet("ivme_paketi", {"ivme_x": 0.3, "ivme_y": 0.4, "ivme_z": 9.7}) is True
    assert len(logger) == 2

    rendered = logger.render_ascii()
    assert "ivme_paketi.ivme_x[0]" in rendered
    assert "ivme_paketi.ivme_y[1]" in rendered
    assert "ivme_paketi.ivme_z[1]" in rendered

    csv_out = logger.export_csv(tmp_path / "grid.csv")
    jsonl_out = logger.export_jsonl(tmp_path / "grid.jsonl")
    assert csv_out.exists() and jsonl_out.exists()

    df_sim = generate_synthetic_imu_dataset(duration_seconds=0.2, sampling_rate_hz=200.0, seed=1)
    stream = simulate_imu_packet_stream(df_sim, max_samples=5)
    assert len(stream) == 15


def test_udp_streamer_tum_vi_jsonl_and_html_report(tmp_path: Path) -> None:
    """Verify UDP JSON packet builder, TUM-VI & JSONL loaders, and HTML report."""
    df = generate_synthetic_imu_dataset(duration_seconds=0.5, sampling_rate_hz=200.0, seed=42)
    captured: list[bytes] = []
    count = stream_dataframe_udp(df, max_packets=5, realtime_pacing=False, on_packet=captured.append)
    assert count == 5
    parsed = json.loads(captured[0].decode("utf-8"))
    assert "timestamp" in parsed and "imu" in parsed and "ax" in parsed["imu"]

    # TUM-VI format CSV test
    tum_csv = tmp_path / "tum_vi.csv"
    tum_csv.write_text(
        "#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n"
        "1520530300000000000,0.01,0.02,0.03,0.1,0.2,9.8\n"
        "1520530300005000000,0.01,0.02,0.03,0.1,0.2,9.8\n",
        encoding="utf-8",
    )
    tum_bundle = load_imu_csv(tum_csv)
    assert pytest.approx(tum_bundle.report.estimated_sampling_rate_hz, rel=1e-3) == 200.0

    # JSONL telemetry loader test
    jsonl_file = tmp_path / "imu.jsonl"
    jsonl_file.write_bytes(b"\n".join(captured) + b"\n")
    df_jsonl = load_imu_jsonl(jsonl_file)
    assert len(df_jsonl) == 5

    # HTML report test
    report_file = generate_html_report(
        output_path=tmp_path / "report.html",
        dataset_name="test.csv",
        summary_kpis={"Samples": "101", "Rate": "200 Hz"},
        kalibr_params={"gyroscope_noise_density": 0.001},
        recommended_cutoff_hz=6.0,
        watch_grid_html="<table></table>",
        grid_logger_html="<table></table>",
        plot_paths=[],
        extra_notes=["Unit test note"],
    )
    assert report_file.exists()
    assert "VIO Data Analyzer" in report_file.read_text(encoding="utf-8")
