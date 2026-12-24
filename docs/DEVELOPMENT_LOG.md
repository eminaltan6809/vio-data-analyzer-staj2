# Development Log — VIO Data Analyzer

This document tracks the chronological engineering progress, architectural decisions, issues encountered, and verification results across all project phases.

---

## Phase 1: Environment & Project Structure
**Date:** 2026-11-02  
**Status:** Completed

### 1. Workspace & Environment Inspection
- Inspected workspace directory `c:\Users\emin\Desktop\viodataanalyzer` (initially empty).
- Verified OS environment: Microsoft Windows NT `10.0.26300.0` (Windows 11).
- Verified Python 3.11 installation at `C:\Users\emin\AppData\Local\Programs\Python\Python311\python.exe` (`Python 3.11.9`) and `py -3.11` launcher (`-V:3.11 * Python 3.11 (64-bit)`).
- **Issue Noted & Resolved (1 — `py -3.11` Registry Lookup):** Confirmed `py -3.11 --version` and `py --list` properly detect `Python 3.11.9` on the host machine via `HKCU\Software\Python\PythonCore`. No system restart is needed.
- **Issue Noted & Resolved (2 — PowerShell `Activate.ps1` Execution Policy):** Windows default PowerShell execution policy was `Undefined` (effectively `Restricted`), blocking `.venv\Scripts\Activate.ps1`. Resolved permanently for the user account by setting `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force`. Verified `.venv\Scripts\Activate.ps1` now runs directly without errors.
- **Issue Noted & Resolved (3 — Matplotlib Cache Directory):** Added `_ensure_writable_mpl_config()` in `src/__init__.py` to use `C:\Users\emin\.matplotlib` when writable and automatically fall back to `.matplotlib_cache/` when write access outside the project root is restricted.
- **Issue Noted & Resolved (4 — Git Installation):** Verified Git `2.56.0.windows.4` installed at `C:\Program Files\Git\cmd\git.exe`. Initialized the local Git repository (`git init`) and verified `.gitignore` rules exclude `.venv/`, `.pytest_cache/`, `.matplotlib_cache/`, and `__pycache__/`.

### 2. Project Architecture & Skeleton Creation
- Created the modular directory structure (`data/raw`, `data/processed`, `data/samples`, `src`, `tests`, `plots`, `docs`).
- Created `requirements.txt` pinning stable ranges for `numpy`, `pandas`, `scipy`, `matplotlib`, and `pytest`.
- Installed core dependencies into `.venv`:
  - `numpy==1.26.4`
  - `pandas==2.2.3`
  - `scipy==1.14.1`
  - `matplotlib==3.9.4`
  - `pytest==8.4.2`
- Configured `MPLCONFIGDIR` in `src/__init__.py` to `.matplotlib_cache/` inside the project root so Matplotlib font caching works cleanly without needing write access to `C:\Users\emin\.matplotlib`.
- Implemented Phase 1 verification script in `src/main.py` and initial sanity test in `tests/test_data_loader.py`.
- Created module skeletons for `data_loader.py`, `imu_analysis.py`, `filtering.py`, `statistics.py`, and `visualization.py`.
- Verified execution of `python -m src.main` and `python -m pytest -v` (1 passed).

---

## Phase 2: Data Infrastructure
**Date:** 2026-11-02  
**Status:** Completed

### 1. CSV Schema & EuRoC MAV Format Compatibility
- Defined canonical 7-column IMU schema: `timestamp` ($\text{s}$), `ax, ay, az` ($\text{m/s}^2$), `gx, gy, gz` ($\text{rad/s}$).
- Added automatic schema detection (`dataset_format="auto"`) in `src/data_loader.py` supporting both the standard schema and the ASL ETH Zurich **EuRoC MAV** IMU format (`#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]`).
- **Architectural Decision (EuRoC 64-bit Nanosecond Timestamps):** EuRoC MAV timestamps are 19-digit Unix epoch nanoseconds (`~1.4036e18 ns`). Direct conversion to IEEE-754 `float64` epoch seconds (`ts_ns * 1e-9`) exceeds the 53-bit significand (~15–17 decimal digits), introducing $\sim 0.24\ \mu\text{s}$ quantization error. `load_imu_csv` therefore subtracts the initial timestamp in 64-bit integer arithmetic (`(ts_ns - ts_ns[0]) * 1e-9`) when `euroc_zero_start=True` (default), preserving exact nanosecond intervals.

### 2. Synthetic Sample Dataset Generation
- Implemented `generate_synthetic_imu_dataset()` and `save_synthetic_sample_files()` using a deterministic seed (`seed=42`, $200\text{ Hz}$, $10.0\text{ s}$, $2001$ samples, $\sigma_{\text{jitter}} = 20\ \mu\text{s}$).
- Generated `data/samples/synthetic_imu.csv` (Standard format) and `data/samples/synthetic_euroc_imu.csv` (EuRoC MAV format).
- Created `data/samples/README.md` explicitly documenting that the sample datasets are synthetic simulations and must never be represented as real-world physical sensor recordings.

### 3. Validation & Unit Testing
- Implemented `load_imu_csv()`, `estimate_sampling_frequency()`, `IMUDataValidationReport`, `IMUDataBundle`, and `DataLoaderError`.
- Added 9 comprehensive unit tests in `tests/test_data_loader.py` covering standard/EuRoC loading, missing/empty/header-only files, missing columns, missing value policies (`raise`, `drop`, `interpolate`), corrupted/infinite values, duplicate/non-monotonic timestamps, and dropout-resilient frequency estimation.
- Executed `pytest -v`: **9 passed**.

---

## Phase 3: IMU Analysis, Statistics & Visualization
**Date:** 2026-11-02  
**Status:** Completed

### 1. Statistical & Noise Density Module (`src/statistics.py`)
- Implemented `compute_axis_statistics()` and `compute_imu_statistics_table()` covering all 6 IMU axes (`ax, ay, az, gx, gy, gz`) plus 3D vector norms (`accel_norm`, `gyro_norm`).
- Added first-difference white noise estimator ($\hat{\sigma}_{\text{noise}} = \text{std}(\Delta x)/\sqrt{2}$) and spectral noise density ($\hat{\sigma}_{\text{noise}}/\sqrt{f_s}$) to link empirical IMU data directly to Kalman filter process noise covariance $\mathbf{Q}_c$.

### 2. Sampling Interval & Dropout Detection (`src/imu_analysis.py`)
- Implemented `analyze_sampling_intervals()`, `analyze_imu_data()`, and `format_analysis_report()`.
- Added configurable gap detection (`dt > gap_threshold_factor * median_dt`) that flags dropped IMU measurements and estimates the number of missing samples per gap.

### 3. Visualization (`src/visualization.py`) & Testing (`tests/test_statistics.py`)
- Implemented `plot_accelerometer_timeseries()`, `plot_gyroscope_timeseries()`, `plot_sampling_intervals()`, and `plot_statistical_distributions()` using Matplotlib (`Agg` backend, 150 DPI, labeled axes with physical units and legends).
- Added 6 unit tests in `tests/test_statistics.py`. Executed `pytest -v`: **15 passed**.

---

## Phase 4: Signal Filtering
**Date:** 2026-11-02  
**Status:** Completed

### 1. Moving Average & Butterworth Low-Pass Filters (`src/filtering.py`)
- Implemented `moving_average_filter()` (`centered` and `causal` modes) and `butterworth_lowpass_filter()` (`scipy.signal.butter` second-order sections with `sosfiltfilt` zero-phase offline mode and `sosfilt` causal mode).
- Added strict parameter and Nyquist cutoff validation (`0 < cutoff_hz < 0.5 * sampling_rate_hz`) raising `FilterConfigurationError`.
- Implemented `compare_raw_and_filtered()` to quantify RMS residual, high-frequency noise reduction percentage (~85–92% noise reduction on synthetic 200 Hz IMU signals), correlation, and max absolute difference.
- Documented engineering limitations of Moving Average and Butterworth filters in VIO pipelines (sidelobe leakage, causal group delay, non-causal zero-phase restrictions).
- Added 5 unit tests in `tests/test_filtering.py` and generated `plots/filtering_comparison_accel.png` and `plots/filtering_comparison_gyro.png`. Executed `pytest -v`: **20 passed**.

---

## Phase 5: PlotJuggler Investigation & Integration
**Date:** 2026-11-02  
**Status:** Completed

- Authored `docs/PLOTJUGGLER_RESEARCH.md` covering PlotJuggler's internal C++/Qt architecture (`PlotDataMapRef`, `PlotData`, Qwt), Windows 11 source build requirements (MSVC 2022, CMake, Qt 5.15, Conda-Forge build pipeline), environment feasibility assessment, CSV import workflow, reactive Lua functions, and C++ `TransformFunction_SISO` plugin blueprint.
- Exported `data/samples/plotjuggler_imu_comparison.csv` (combining raw, Moving Average, and Butterworth filtered IMU axes) and `data/samples/plotjuggler_vio_layout.xml` (ready-to-load PlotJuggler layout with custom Lua 3D acceleration norm).

---

## Phase 6: Kalman Filter & MSCKF Research
**Date:** 2026-11-02  
**Status:** Completed

- Authored `docs/KALMAN_FILTERS.md` detailing Linear KF, EKF, and 15-state Error-State Kalman Filter (ESKF) mathematics, quaternion error kinematics on $SO(3)$, IMU measurement models, continuous-time error-state Jacobians, and how `src/statistics.py` and `src/imu_analysis.py` outputs parameterize $\mathbf{Q}_c$.
- Authored `docs/MSCKF_RESEARCH.md` detailing MSCKF sliding-window stochastic camera cloning, perspective projection residuals, Gauss-Newton multi-view triangulation, QR left-nullspace projection ($\mathbf{A}_j^\top \mathbf{H}_{f,j} = \mathbf{0}$), computational complexity ($\mathcal{O}(M)$ vs. $\mathcal{O}(M^3)$), advantages/limitations, and academic bibliography.

---

## Phase 7: Finalization & Verification
**Date:** 2026-11-02  
**Status:** Completed

- Ran full end-to-end CLI pipeline (`python -m src.main`) on both `data/samples/synthetic_imu.csv` and `data/samples/synthetic_euroc_imu.csv`.
- Downloaded the real ETH Zurich EuRoC MAV `V1_01_easy` ADIS16448 200 Hz IMU dataset (`data/raw/euroc_V1_01_easy_imu0.csv`, 29,120 samples, 145.60 seconds) and executed `python -m src.main --input data/raw/euroc_V1_01_easy_imu0.csv --prefix euroc`:
  - Verified exact $200.003\text{ Hz}$ median sampling rate ($\Delta t = 4.9999\text{ ms}$, clock jitter $\sigma_{\Delta t} = 0.11\ \mu\text{s}$, 0 dropped packets).
  - Verified 3D mean acceleration norm $\|\mathbf{a}\|_2 = 9.8012\ \text{m/s}^2$.
  - Verified that the 4th-order $6\text{ Hz}$ Butterworth LPF attenuates **98.99%–99.43%** of the hexacopter rotor vibration noise on the accelerometer axes (`ax, ay, az`) and **85.55%–94.34%** on the gyroscope axes (`gx, gy, gz`).
  - Saved real EuRoC diagnostic plots to `plots/euroc_*.png` and PlotJuggler comparison CSV to `data/processed/euroc_plotjuggler_imu_comparison.csv`.
- Inspected the locally installed **PlotJuggler 4.0.0** (`C:\Program Files\PlotJuggler4\bin\PlotJuggler4.exe`) and ran `pj-plugin-check.exe "C:\Program Files\PlotJuggler4\lib\plotjuggler\plugins"` (`"outcome": "admitted"`, verifying ABI v5 plugins `csv-loader v1.0.6`, `toolbox-transform-editor v1.0.4`, and `toolbox-quaternion`).
- Ran complete Pytest suite (`python -m pytest -v`): **20 passed in 20 tests**.
- Completed `README.md` and `docs/DEVELOPMENT_LOG.md`.

---

## Phase 8: Advanced IMU Analytics, Estimation Prototypes, Multi-Packet Telemetry Grid & PlotJuggler Extension
**Date:** 2026-12-23  
**Status:** Completed

### 1. Spectral PSD, Static Alignment & Overlapping Allan Variance
- Implemented `src/spectral_analysis.py` (`compute_axis_psd`, `analyze_imu_spectrum`, `recommend_butterworth_cutoff`, `detect_static_segments`):
  - Computes Welch Power Spectral Density, dominant vibration peaks, 95% cumulative signal power bandwidth (`11.72 Hz` on EuRoC `V1_01_easy`), and stationary segment detection for initial gyro bias and gravity tilt alignment.
- Implemented `src/allan_variance.py` (`compute_allan_deviation`, `analyze_imu_allan_variance`, `export_kalibr_noise_params`):
  - Computes $O(N)$ Overlapping Allan Deviation across logarithmically spaced cluster sizes $\tau$ and extracts Kalibr/OpenVINS-compatible White Noise ($N$), Bias Instability ($B$), and Rate Random Walk ($K$).

### 2. Extended Filtering & Group Delay Analysis (`src/filtering.py`)
- Added 2nd-order IIR Notch filter (`notch_filter`, `apply_notch_to_imu`) for narrowband rotor-harmonic rejection.
- Added 1D Median filter (`median_filter_signal`, `apply_median_to_imu`) for impulsive spike/outlier rejection.
- Added theoretical passband group delay (`compute_butterworth_group_delay`: `83.04 ms` for 4th-order `6.0 Hz` causal Butterworth at `200 Hz`) and empirical cross-correlation lag estimation (`estimate_causal_lag_ms`).

### 3. Kinematic Dead-Reckoning & Attitude ESKF (`src/estimation.py`)
- Implemented 6-DoF IMU strapdown dead-reckoning (`run_strapdown_dead_reckoning`), Complementary Filter (`run_complementary_attitude_filter`), 6-state Attitude Error-State Kalman Filter (`run_attitude_eskf`), and EuRoC ground-truth evaluator (`evaluate_attitude_against_euroc_gt`).
- Verified on EuRoC `V1_01_easy` (`145.6 s`): pure IMU-only dead-reckoning drifts by `2448.14 m` without visual updates, while the 6-state Attitude ESKF tracks Roll/Pitch and estimates online gyroscope bias.

### 4. Multi-Packet Field Grid & Packet Grid Logger (`src/telemetry_grid.py`)
- Implemented `MultiPacketFieldGrid` (extensible $N$-row watch table tracking latest values across heterogeneous packets, e.g., `timestamp` from `zaman_paketi` and `ivme` from `ivme_paketi`) with ASCII table and DataFrame rendering.
- Implemented `PacketGridLogger` (append-mode multi-field logger subscribing to a single packet and logging $K$ fields row-by-row as `packet.field[row_idx]`, with CSV and JSONL export).

### 5. PlotJuggler 4 Live Streaming, Scripts & Native C++ Extension Package
- Implemented `src/pj_bridge_streamer.py` (`stream_dataframe_udp`) for real-time UDP/JSON telemetry streaming to PlotJuggler 4.
- Added ready-to-use `# pj-script: python` Transform Editor scripts under `scripts/pj_transforms/` (`vio_butterworth_lpf.py`, `vio_accel_norm_3d.py`, `vio_moving_average.py`).
- Created cross-platform (Linux `.so` & Windows `.dll`) Qt6/CMake PlotJuggler 4 `Toolbox` plugin package in `extensions/plotjuggler_telemetry_grid/` (`manifest.json`, `CMakeLists.txt`, `telemetry_grid_toolbox.hpp`, `telemetry_grid_toolbox.cpp`, `README.md`). *Note: Not compiled on this Windows machine because MSVC/CMake/Qt6 SDK are not installed; ready to compile on Ubuntu Linux.*

### 6. Multi-Format Support, Interactive HTML Report & Cross-Platform Linux CI
- Extended `src/data_loader.py` to support **TUM-VI** (`#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z`) and **JSONL** (`load_imu_jsonl`) telemetry formats.
- Implemented `src/report_generator.py` generating self-contained HTML5 engineering dashboards (`reports/vio_analysis_report.html`, `reports/euroc_vio_analysis_report.html`) with KPI cards, telemetry grid tables, Kalibr noise parameters, and base64-embedded PNG plots.
- Added `pyproject.toml` (`vio-analyzer` CLI entry point) and `.github/workflows/ci.yml` (automated `pytest` and CLI verification on `ubuntu-latest` and `windows-latest` for Python `3.11` and `3.12`).

### 7. Verification
- Executed `.\.venv\Scripts\python.exe -m pytest -v`: **26 passed** (100% pass rate across `test_data_loader.py`, `test_filtering.py`, `test_statistics.py`, and `test_advanced_modules.py`).
- Executed `.\.venv\Scripts\python.exe -m src.main` and `.\.venv\Scripts\python.exe -m src.main --input data/raw/euroc_V1_01_easy_imu0.csv --prefix euroc`: all 9 diagnostic plots, CSVs, and HTML reports generated cleanly.

---

## Phase 9: Localhost Web Dashboard, On-Manifold Pre-integration, EuRoC Ground-Truth Validation & Multi-Dataset Comparison
**Date:** 2026-12-23  
**Status:** Completed

### 1. Real EuRoC `V1_01_easy` Ground-Truth Validation (`src/estimation.py`, `src/visualization.py`)
- Downloaded `data/raw/euroc_V1_01_easy_gt.csv` (`4,881,721` bytes, `28,712` state ground-truth samples).
- Upgraded `evaluate_attitude_against_euroc_gt()` to align IMU and ground-truth nanosecond epochs (`imu_start_timestamp_ns`) and compute yaw-invariant 3D gravity-tilt error via `SO(3)` rotation matrices.
- Verified on `28,712` matched samples:
  - **6-State Attitude ESKF:** `tilt_rmse_deg = 4.084°`, `pitch_rmse_deg = 2.059°`.
  - **Euler Complementary Filter:** `tilt_rmse_deg = 39.159°` (demonstrating Euler wraparound / bias drift limitations vs. quaternion ESKF).
- Added `plot_gt_attitude_error()` in `src/visualization.py`.

### 2. On-Manifold IMU Pre-integration (`src/preintegration.py`)
- Implemented Forster-style `SO(3)` IMU pre-integration (`preintegrate_imu_segment`, `run_camera_rate_preintegration`, `preintegration_summary_dataframe`) computing $\Delta \mathbf{R}_{ij}, \Delta \mathbf{v}_{ij}, \Delta \mathbf{p}_{ij}$ and $9 \times 9$ tangent-space covariance propagation across 20 Hz camera keyframe intervals.

### 3. Multi-Dataset Batch Comparison & Live UDP Receiver (`src/comparator.py`, `src/pj_bridge_streamer.py`)
- Implemented `compare_datasets()` and CLI `--compare` flag to benchmark multiple datasets side-by-side.
- Added `LiveUDPPacketReceiver` in `src/pj_bridge_streamer.py` to receive live UDP JSON packets in a background thread and route them into `MultiPacketFieldGrid` and `PacketGridLogger`.
- Added `extensions/plotjuggler_telemetry_grid/build_linux.sh` for one-command Ubuntu Linux compilation of the PlotJuggler C++ Toolbox plugin.

### 4. Interactive Localhost Web Dashboard (`src/web_app.py`)
- Built a zero-dependency `ThreadingHTTPServer` web application (`python -m src.web_app --port 8080` or `python -m src.main --serve`) with 5 interactive tabs:
  1. **Analiz & Filtreleme** (live parameter tuning for Moving Average, Butterworth, and Notch filters + KPI cards + diagnostic plots)
  2. **Multi-Packet Grid & Grid Logger** (live add/remove $N$ watch fields, configure $K$ logger fields, simulate 200 Hz packet streams, export CSV)
  3. **PSD, Allan Variance & Kalibr** (power spectral density, overlapping ADEV curves, and Kalibr/OpenVINS YAML output)
  4. **ESKF, Pre-integration & Ground-Truth** (Attitude ESKF vs. EuRoC Ground-Truth RMSE + 20 Hz IMU pre-integration table)
  5. **Çoklu Kıyaslama & PlotJuggler** (multi-dataset benchmark table + PlotJuggler 4 integration guide)

### 5. Verification
- Executed `.\.venv\Scripts\python.exe -m pytest -v`: **31 passed** (`test_phase9_features.py` added 5 tests covering pre-integration, multi-dataset comparison, live UDP receiver, EuRoC ground-truth evaluator, and localhost Web Dashboard endpoints).
- Executed `python -m src.main --compare data/samples/synthetic_imu.csv data/samples/synthetic_euroc_imu.csv data/raw/euroc_V1_01_easy_imu0.csv`: verified side-by-side comparison table.
