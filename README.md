# Visual-Inertial Navigation Data Analyzer (VIO Data Analyzer)

A cross-platform (Linux & Windows) Python `>= 3.11` engineering suite designed to load, validate, analyze, filter, estimate, and visualize Inertial Measurement Unit (IMU) sensor data used in Visual-Inertial Odometry (VIO) and Visual-Inertial Navigation systems.

> **Scope Statement:** This repository is a **sensor telemetry, IMU data quality analysis, digital filtering, attitude/pre-integration diagnostics, and PlotJuggler integration workbench**, accompanied by theoretical research on **Kalman Filtering (KF, EKF, ESKF)** and **MSCKF**. It is **not** a complete visual-inertial SLAM/MSCKF estimator.

---

## 1. Objectives & Capabilities

1. **Multi-Format Data Infrastructure (`src/data_loader.py`)**:
   - Load and validate 6-axis IMU measurements (`timestamp, ax, ay, az, gx, gy, gz`).
   - Auto-detect **Standard CSV**, **ETH Zurich EuRoC MAV** (`#timestamp [ns], w_RS_S_x...`), **TUM-VI**, and **JSONL** telemetry logs with 64-bit integer nanosecond timestamp precision.
   - Handle missing/corrupted cells (`raise`, `drop`, `interpolate`), timestamp monotonicity checks, and dropout-resilient sampling rate estimation.
2. **Statistical, Spectral & Stochastic Noise Analysis (`src/imu_analysis.py`, `src/statistics.py`, `src/spectral_analysis.py`, `src/allan_variance.py`)**:
   - Compute per-axis and 3D-norm (`accel_norm`, `gyro_norm`) statistics, interval jitter ($\Delta t$), and dropped-packet gap counts.
   - Compute Welch Power Spectral Density (PSD), dominant vibration peaks, 95%-power bandwidth Butterworth cutoff recommendations, and static segment detection.
   - Compute $O(N)$ Overlapping Allan Deviation (ADEV) curves and export **Kalibr / OpenVINS** noise density parameters ($N, B, K$).
3. **Digital Signal Filtering (`src/filtering.py`)**:
   - Configurable **Moving Average** (`centered` & `causal`), **Butterworth Low-Pass** (`sosfiltfilt` zero-phase & `sosfilt` causal), **IIR Notch**, and **Median** filters.
   - Theoretical passband group-delay and empirical cross-correlation lag analysis.
4. **Kinematics, Attitude ESKF & On-Manifold Pre-integration (`src/estimation.py`, `src/preintegration.py`)**:
   - 6-DoF Strapdown Dead-Reckoning drift demonstration, Complementary Filter, and 6-state **Attitude Error-State Kalman Filter (ESKF)** validated against real EuRoC `V1_01_easy` Ground-Truth (`4.08°` 3D tilt RMSE).
   - Forster-style $SO(3)$ **On-Manifold IMU Pre-integration** ($\Delta\mathbf{R}, \Delta\mathbf{v}, \Delta\mathbf{p}$ + $9\times 9$ covariance propagation) across 20 Hz camera keyframe intervals.
5. **Multi-Packet Telemetry Grid, Grid Logger & Localhost Web Dashboard (`src/telemetry_grid.py`, `src/web_app.py`, `src/report_generator.py`)**:
   - **`MultiPacketFieldGrid`**: Extensible $N$-row watch grid tracking latest field values across heterogeneous packets.
   - **`PacketGridLogger`**: Append-mode multi-field logger recording `packet.field[idx]` rows with ASCII, CSV, and JSONL export.
   - **Interactive Web Dashboard (`http://127.0.0.1:8080`)**: Zero-dependency localhost UI for live filter tuning, CSV upload, telemetry grid simulation, PSD/ADEV inspection, ESKF/Ground-Truth metrics, and batch comparison (`src/comparator.py`).
6. **PlotJuggler 4 Integration (`src/pj_bridge_streamer.py`, `scripts/pj_transforms/`, `extensions/plotjuggler_telemetry_grid/`)**:
   - Live UDP/JSON streamer (`--stream-udp`), `# pj-script: python` Transform Editor scripts, pre-configured XML layout, and a cross-platform C++17/Qt6 Toolbox plugin source package for Linux (`.so`) and Windows (`.dll`).

---

## 2. Software Architecture

```text
viodataanalyzer/
|-- .github/workflows/ci.yml                # Automated Ubuntu + Windows CI (Python 3.11 & 3.12)
|-- data/
|   |-- raw/                                # Raw external datasets (e.g., EuRoC MAV)
|   |-- processed/                          # Filtered CSVs, Grid Logger exports, PlotJuggler CSVs
|   |-- samples/                            # Synthetic development CSVs & PlotJuggler XML layout
|-- src/
|   |-- __init__.py                         # Package initialization & Matplotlib cache setup
|   |-- main.py                             # Unified CLI (--serve, --compare, --stream-udp, pipeline)
|   |-- web_app.py                          # Localhost interactive Web Dashboard (stdlib HTTP server)
|   |-- data_loader.py                      # Standard, EuRoC MAV, TUM-VI & JSONL loader + validator
|   |-- imu_analysis.py                     # Sampling rate, jitter, & dropout gap analysis
|   |-- statistics.py                       # Descriptive & white-noise density statistics
|   |-- spectral_analysis.py                # Welch PSD, resonance peaks, & static segment detector
|   |-- allan_variance.py                   # Overlapping Allan Deviation & Kalibr noise export
|   |-- filtering.py                        # MA, Butterworth, Notch, Median & Group Delay analysis
|   |-- estimation.py                       # Strapdown Dead-Reckoning, Complementary & Attitude ESKF
|   |-- preintegration.py                   # Forster SO(3) On-Manifold IMU Pre-integration
|   |-- telemetry_grid.py                   # Multi-Packet Field Grid & Packet Grid Logger
|   |-- pj_bridge_streamer.py               # Live UDP/JSON streamer & LiveUDPPacketReceiver
|   |-- comparator.py                       # Multi-dataset batch benchmark comparator
|   |-- report_generator.py                 # Self-contained HTML5 engineering report generator
|   |-- visualization.py                    # Matplotlib time-series, PSD, ADEV, ESKF & GT plots
|   |-- generate_report_visuals.py          # High-DPI Turkish technical diagrams & report figures
|-- scripts/pj_transforms/                  # PlotJuggler 4 '# pj-script: python' transform scripts
|-- extensions/plotjuggler_telemetry_grid/  # Cross-platform Qt6/C++ PlotJuggler Toolbox plugin source
|-- tests/                                  # 31 automated Pytest unit & API tests
|-- plots/                                  # Generated diagnostic figures
|-- reports/                                # Generated self-contained HTML reports
|-- docs/                                   # KALMAN_FILTERS.md, MSCKF_RESEARCH.md, PLOTJUGGLER_RESEARCH.md, DEVELOPMENT_LOG.md
|-- pyproject.toml
|-- requirements.txt
|-- .gitignore
|-- README.md
```

---

## 3. Technologies & Dependencies

- **Platforms:** Linux (Ubuntu) & Windows 11 (`Python >= 3.11`)
- **Core Dependencies (`requirements.txt`):** `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`
- **External Visualization:** PlotJuggler (`>= 3.x` / `4.0.0`)

---

## 4. Installation

### Linux (Ubuntu)
```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 5. Usage

### Launch the Interactive Localhost Web Dashboard
```bash
python -m src.web_app --port 8080
# or via main CLI:
python -m src.main --serve --port 8080
```
Open **`http://127.0.0.1:8080`** in your browser.

### Run the Complete CLI Pipeline
```bash
# Default synthetic 200 Hz IMU pipeline
python -m src.main

# Analyze a real EuRoC MAV / TUM-VI CSV with custom filter settings
python -m src.main --input data/raw/euroc_V1_01_easy_imu0.csv --ma-window 15 --bw-cutoff 8.0 --bw-order 4 --prefix euroc

# Compare multiple IMU datasets side-by-side
python -m src.main --compare data/samples/synthetic_imu.csv data/raw/euroc_V1_01_easy_imu0.csv

# Stream live UDP JSON packets to PlotJuggler 4 (port 9870)
python -m src.main --input data/samples/synthetic_imu.csv --stream-udp --udp-port 9870
```

---

## 6. Dataset Formats

### 6.1 Standard VIO IMU CSV Format (`dataset_format="standard"`)
| Column | Unit | Description |
| :--- | :--- | :--- |
| `timestamp` | $\text{s}$ | Monotonically increasing timestamp in seconds |
| `ax`, `ay`, `az` | $\text{m/s}^2$ | 3-axis linear acceleration (specific force in body frame) |
| `gx`, `gy`, `gz` | $\text{rad/s}$ | 3-axis angular velocity in body frame |

### 6.2 EuRoC MAV & TUM-VI CSV Formats (`dataset_format="euroc"` or `"auto"`)
Compatible with `mav0/imu0/data.csv` from the [ETH Zurich ASL EuRoC MAV Dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/):
```text
#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]
```
> **Note on Synthetic Data:** Files in `data/samples/` (`synthetic_imu.csv`, `synthetic_euroc_imu.csv`, `plotjuggler_imu_comparison.csv`) are **deterministic synthetic simulations** generated for testing and development, never real physical sensor recordings.

---

## 7. Testing

```bash
python -m pytest -v
```
- **31 unit & integration tests** across `tests/test_data_loader.py`, `tests/test_statistics.py`, `tests/test_filtering.py`, `tests/test_advanced_modules.py`, and `tests/test_phase9_features.py` validate data loading, edge cases, filtering, spectral/ADEV analysis, ESKF, pre-integration, telemetry grids, UDP streaming, and localhost web API endpoints.

---

## 8. Limitations

1. **Sensor Analysis & Diagnostics Scope (Not a Complete VIO Estimator):** This tool validates, characterizes, and filters IMU signals and provides attitude/pre-integration diagnostics; it does not perform visual feature tracking or full 6-DoF MSCKF SLAM.
2. **Digital Filtering Trade-offs in VIO:** Zero-phase Butterworth filtering (`sosfiltfilt`) is non-causal (offline only), while causal IIR/FIR filtering introduces passband group delay that must be accounted for in real-time camera-IMU fusion.
3. **Allan Deviation Record Length:** Extracting long-term Rate Random Walk ($K$) accurately requires multi-hour static IMU logs; short flight logs reliably capture white noise ($N$) and short-term bias instability ($B$).
