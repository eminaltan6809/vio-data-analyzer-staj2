"""
CLI Entry Point & Pipeline Runner for VIO Data Analyzer.

Orchestrates the modular components (data_loader, imu_analysis, statistics,
filtering, and visualization) without embedding domain logic directly in main.py.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np

from src.allan_variance import analyze_imu_allan_variance, export_kalibr_noise_params
from src.data_loader import load_imu_csv, save_synthetic_sample_files
from src.estimation import (
    run_attitude_eskf,
    run_complementary_attitude_filter,
    run_strapdown_dead_reckoning,
)
from src.filtering import (
    apply_butterworth_to_imu,
    apply_moving_average_to_imu,
    compare_raw_and_filtered,
    compute_butterworth_group_delay,
)
from src.imu_analysis import analyze_imu_data, format_analysis_report
from src.pj_bridge_streamer import stream_dataframe_udp
from src.report_generator import generate_html_report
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
    plot_gyroscope_timeseries,
    plot_imu_psd,
    plot_raw_vs_filtered_comparison,
    plot_sampling_intervals,
    plot_statistical_distributions,
)


def verify_environment() -> bool:
    """Verify Python interpreter, required packages, and project layout."""
    print("=" * 60)
    print("VIO Data Analyzer - Phase 1 Environment Verification")
    print("=" * 60)
    print(f"OS Platform      : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python Version   : {sys.version.split()[0]}")
    print(f"Executable       : {sys.executable}")
    print(f"Virtual Env      : {sys.prefix != sys.base_prefix} ({sys.prefix})")
    print("-" * 60)

    if sys.version_info < (3, 11):
        print(f"[ERROR] Expected Python >= 3.11, got {sys.version_info.major}.{sys.version_info.minor}")
        return False

    required_packages = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("scipy", "SciPy"),
        ("matplotlib", "Matplotlib"),
        ("pytest", "Pytest"),
    ]

    all_ok = True
    print("Installed Dependencies:")
    for module_name, display_name in required_packages:
        try:
            mod = __import__(module_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  [OK] {display_name:<12} : v{version}")
        except ImportError as exc:
            print(f"  [MISSING] {display_name:<7} : {exc}")
            all_ok = False

    print("-" * 60)
    project_root = Path(__file__).resolve().parent.parent
    expected_dirs = [
        "data/raw",
        "data/processed",
        "data/samples",
        "src",
        "tests",
        "plots",
        "docs",
    ]
    print("Directory Structure Check:")
    for rel_dir in expected_dirs:
        dir_path = project_root / rel_dir
        exists = dir_path.is_dir()
        status = "OK" if exists else "MISSING"
        print(f"  [{status}] {rel_dir}")
        if not exists:
            all_ok = False

    print("=" * 60)
    if all_ok:
        print("Phase 1 verification PASSED.")
    else:
        print("Phase 1 verification FAILED.")
    return all_ok


def run_analysis_pipeline(
    input_csv: Path | None = None,
    ma_window: int = 11,
    bw_cutoff_hz: float = 6.0,
    bw_order: int = 4,
    output_prefix: str = "",
    stream_udp: bool = False,
    udp_host: str = "127.0.0.1",
    udp_port: int = 9870,
) -> int:
    """Run the end-to-end IMU loading, analysis, filtering, estimation, grid, and reporting workflow."""
    project_root = Path(__file__).resolve().parent.parent
    samples_dir = project_root / "data" / "samples"
    processed_dir = project_root / "data" / "processed"
    plots_dir = project_root / "plots"
    reports_dir = project_root / "reports"

    if input_csv is None:
        sample_paths = save_synthetic_sample_files(samples_dir)
        input_csv = sample_paths["standard_csv"]
        print(f"[INFO] Generated synthetic sample datasets in: {samples_dir}")

    print(f"[INFO] Loading IMU dataset: {input_csv}")
    bundle = load_imu_csv(input_csv, dataset_format="auto")
    raw_df = bundle.df
    fs = bundle.report.estimated_sampling_rate_hz

    analysis_result = analyze_imu_data(raw_df)
    print(format_analysis_report(analysis_result))

    # Spectral PSD, Static Alignment, and Overlapping Allan Variance
    spectrum_results = analyze_imu_spectrum(raw_df, sampling_rate_hz=fs)
    rec_cutoff_hz = recommend_butterworth_cutoff(spectrum_results, sampling_rate_hz=fs)
    static_report = detect_static_segments(raw_df, sampling_rate_hz=fs)
    adev_results = analyze_imu_allan_variance(raw_df, sampling_rate_hz=fs)
    kalibr_params = export_kalibr_noise_params(adev_results)

    print(f"[INFO] Spectral 95%-BW Recommended Butterworth Cutoff : {rec_cutoff_hz:.2f} Hz")
    print(
        f"[INFO] Static Segments: {static_report.static_sample_count}/{static_report.total_samples} "
        f"({static_report.static_fraction * 100:.1f}%), Init Roll={static_report.estimated_initial_roll_deg:.2f} deg, "
        f"Pitch={static_report.estimated_initial_pitch_deg:.2f} deg"
    )

    # Apply Moving Average and Butterworth Low-Pass filters
    ma_df = apply_moving_average_to_imu(raw_df, window_size=ma_window, mode="centered")
    bw_df = apply_butterworth_to_imu(
        raw_df,
        cutoff_hz=bw_cutoff_hz,
        sampling_rate_hz=fs,
        order=bw_order,
        zero_phase=True,
    )
    gd_info = compute_butterworth_group_delay(cutoff_hz=bw_cutoff_hz, sampling_rate_hz=fs, order=bw_order)

    ma_metrics = compare_raw_and_filtered(raw_df, ma_df)
    bw_metrics = compare_raw_and_filtered(raw_df, bw_df)

    print("\n" + "=" * 72)
    print(f"FILTER COMPARISON 1: Moving Average (window_size={ma_window}, centered)")
    print("=" * 72)
    print(ma_metrics.to_string(float_format=lambda x: f"{x:9.5f}"))

    print("\n" + "=" * 72)
    print(
        f"FILTER COMPARISON 2: Butterworth LPF (fc={bw_cutoff_hz} Hz, order={bw_order}, "
        f"causal passband delay={gd_info['passband_mean_delay_ms']:.2f} ms)"
    )
    print("=" * 72)
    print(bw_metrics.to_string(float_format=lambda x: f"{x:9.5f}"))
    print("=" * 72)

    # Kinematic Dead-Reckoning & Attitude ESKF Prototypes
    strapdown_res = run_strapdown_dead_reckoning(
        raw_df, gyro_bias=static_report.estimated_gyro_bias
    )
    comp_res = run_complementary_attitude_filter(raw_df, alpha=0.98)
    eskf_res = run_attitude_eskf(
        raw_df,
        gyro_noise_std=float(analysis_result.gyroscope_summary["gx"]["high_freq_noise_std"] or 0.015),
    )
    print(
        f"[INFO] Strapdown Dead-Reckoning Final Drift (no camera): {strapdown_res.final_position_drift_m:.2f} m"
    )
    print(
        f"[INFO] Attitude ESKF Final Gyro Bias Estimate: "
        f"({eskf_res.final_gyro_bias[0]:.5f}, {eskf_res.final_gyro_bias[1]:.5f}, {eskf_res.final_gyro_bias[2]:.5f}) rad/s"
    )

    # Multi-Packet Field Grid & Packet Grid Logger
    watch_grid = MultiPacketFieldGrid()
    watch_grid.add_entry("zaman_paketi", "timestamp", label="timestamp", unit="s")
    watch_grid.add_entry("ivme_paketi", "ivme_z", label="ivme (az)", unit="m/s^2")
    watch_grid.add_entry("jiroskop_paketi", "gyro_z", label="gyro (gz)", unit="rad/s")
    grid_logger = PacketGridLogger(
        packet_name="ivme_paketi",
        fields=["ivme_x", "ivme_y", "ivme_z"],
        max_rows=500,
    )
    for pkt_name, payload in simulate_imu_packet_stream(raw_df, max_samples=200):
        watch_grid.ingest_packet(pkt_name, payload, packet_time=payload.get("timestamp"))
        grid_logger.ingest_packet(pkt_name, payload)

    prefix = f"{output_prefix}_" if output_prefix else ""

    # Save processed CSV outputs and PlotJuggler combined CSV
    processed_dir.mkdir(parents=True, exist_ok=True)
    ma_out_csv = processed_dir / f"{prefix}imu_filtered_moving_average.csv"
    bw_out_csv = processed_dir / f"{prefix}imu_filtered_butterworth.csv"
    grid_csv = processed_dir / f"{prefix}grid_logger_ivme.csv"
    ma_df.to_csv(ma_out_csv, index=False)
    bw_df.to_csv(bw_out_csv, index=False)
    grid_logger.export_csv(grid_csv)

    pj_df = raw_df.copy()
    for axis in ("ax", "ay", "az", "gx", "gy", "gz"):
        pj_df[f"ma_{axis}"] = ma_df[axis].round(6)
        pj_df[f"bw_{axis}"] = bw_df[axis].round(6)
    pj_df["eskf_roll_deg"] = np.round(eskf_res.roll_deg, 4)
    pj_df["eskf_pitch_deg"] = np.round(eskf_res.pitch_deg, 4)
    if output_prefix:
        pj_csv = processed_dir / f"{prefix}plotjuggler_imu_comparison.csv"
    else:
        pj_csv = samples_dir / "plotjuggler_imu_comparison.csv"
    pj_df.to_csv(pj_csv, index=False)

    # Generate diagnostic plots in plots/
    filtered_dict = {
        f"Moving Average (w={ma_window})": ma_df,
        f"Butterworth LPF (fc={bw_cutoff_hz} Hz, N={bw_order})": bw_df,
    }
    generated_plots = [
        plot_accelerometer_timeseries(raw_df, plots_dir / f"{prefix}accelerometer_timeseries.png"),
        plot_gyroscope_timeseries(raw_df, plots_dir / f"{prefix}gyroscope_timeseries.png"),
        plot_sampling_intervals(raw_df, plots_dir / f"{prefix}sampling_intervals.png"),
        plot_statistical_distributions(raw_df, plots_dir / f"{prefix}imu_statistical_distributions.png"),
        plot_raw_vs_filtered_comparison(
            raw_df,
            filtered_dict,
            sensor_group="accelerometer",
            output_path=plots_dir / f"{prefix}filtering_comparison_accel.png",
        ),
        plot_raw_vs_filtered_comparison(
            raw_df,
            filtered_dict,
            sensor_group="gyroscope",
            output_path=plots_dir / f"{prefix}filtering_comparison_gyro.png",
        ),
        plot_imu_psd(spectrum_results, plots_dir / f"{prefix}psd_spectrum.png"),
        plot_allan_deviation(adev_results, plots_dir / f"{prefix}allan_deviation.png"),
        plot_attitude_and_drift(
            comp_res,
            eskf_res,
            strapdown_res,
            plots_dir / f"{prefix}attitude_eskf_drift.png",
        ),
    ]

    # Generate self-contained Interactive HTML Engineering Report
    s = analysis_result.sampling
    kpis = {
        "Samples": f"{s.sample_count}",
        "Duration": f"{s.duration_seconds:.2f} s",
        "Sampling Rate": f"{s.estimated_rate_hz:.3f} Hz",
        "Clock Jitter": f"{s.std_dt_seconds * 1e6:.2f} us",
        "Missing Gaps": f"{s.detected_gap_count}",
        "Mean |g|": f"{analysis_result.gravity_magnitude_estimate:.4f} m/s^2",
        "Strapdown Drift": f"{strapdown_res.final_position_drift_m:.1f} m",
    }
    report_path = generate_html_report(
        output_path=reports_dir / f"{prefix}vio_analysis_report.html",
        dataset_name=input_csv.name,
        summary_kpis=kpis,
        kalibr_params=kalibr_params,
        recommended_cutoff_hz=rec_cutoff_hz,
        watch_grid_html=watch_grid.snapshot_dataframe().to_html(index=False),
        grid_logger_html=grid_logger.to_dataframe().head(15).to_html(index=False),
        plot_paths=generated_plots,
        extra_notes=[
            f"Causal Butterworth passband group delay: {gd_info['passband_mean_delay_ms']:.2f} ms (zero-phase sosfiltfilt = 0.00 ms).",
            f"Static segments detected: {static_report.static_sample_count}/{static_report.total_samples} samples ({static_report.static_fraction * 100:.1f}%).",
            f"ESKF final gyro bias estimate: ({eskf_res.final_gyro_bias[0]:.5f}, {eskf_res.final_gyro_bias[1]:.5f}, {eskf_res.final_gyro_bias[2]:.5f}) rad/s.",
        ],
    )

    if stream_udp:
        count = stream_dataframe_udp(pj_df, host=udp_host, port=udp_port, rate_hz=fs)
        print(f"[INFO] Streamed {count} UDP JSON packets to {udp_host}:{udp_port}")

    print("\nGenerated Plots:")
    for p in generated_plots:
        print(f"  [SAVED] {p}")
    print(
        f"Saved Outputs:\n  [SAVED] {ma_out_csv}\n  [SAVED] {bw_out_csv}\n"
        f"  [SAVED] {grid_csv}\n  [SAVED] {pj_csv}\n  [SAVED] {report_path}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visual-Inertial Navigation Data Analyzer (VIO Data Analyzer)"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run only Phase 1 environment verification and exit.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input IMU CSV (standard or EuRoC MAV format). Defaults to synthetic sample.",
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=11,
        help="Moving Average filter window size in samples (default: 11).",
    )
    parser.add_argument(
        "--bw-cutoff",
        type=float,
        default=6.0,
        help="Butterworth low-pass filter cutoff frequency in Hz (default: 6.0).",
    )
    parser.add_argument(
        "--bw-order",
        type=int,
        default=4,
        help="Butterworth filter order (default: 4).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional filename prefix for generated plots and processed CSVs (e.g., 'euroc').",
    )
    parser.add_argument(
        "--stream-udp",
        action="store_true",
        help="Stream IMU + ESKF telemetry as UDP JSON packets to PlotJuggler.",
    )
    parser.add_argument(
        "--udp-host",
        type=str,
        default="127.0.0.1",
        help="Target UDP host for PlotJuggler streaming (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=9870,
        help="Target UDP port for PlotJuggler streaming (default: 9870).",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        default=None,
        help="Compare two or more IMU CSV datasets side-by-side.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the interactive localhost Web Dashboard (http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for --serve web dashboard (default: 8080).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    args = parse_args(argv)
    env_ok = verify_environment()
    if not env_ok:
        return 1
    if args.verify_only:
        return 0
    if args.serve:
        from src.web_app import start_server

        server = start_server(port=args.port)
        actual_port = server.server_address[1]
        print(f"[OK] VIO Data Analyzer Web Dashboard running at: http://127.0.0.1:{actual_port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    if args.compare:
        from src.comparator import compare_datasets

        comp_df = compare_datasets(args.compare, bw_cutoff_hz=args.bw_cutoff, bw_order=args.bw_order)
        print("\n" + "=" * 72)
        print("MULTI-DATASET COMPARISON SUMMARY")
        print("=" * 72)
        print(comp_df.to_string(index=False))
        return 0
    return run_analysis_pipeline(
        input_csv=args.input,
        ma_window=args.ma_window,
        bw_cutoff_hz=args.bw_cutoff,
        bw_order=args.bw_order,
        output_prefix=args.prefix,
        stream_udp=args.stream_udp,
        udp_host=args.udp_host,
        udp_port=args.udp_port,
    )


if __name__ == "__main__":
    sys.exit(main())
