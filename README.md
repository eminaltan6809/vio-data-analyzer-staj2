# Visual-Inertial Navigation Data Analyzer (VIO Data Analyzer)

A modular Python 3.11 engineering tool designed to load, validate, analyze, filter, and visualize Inertial Measurement Unit (IMU) sensor data used in Visual-Inertial Odometry (VIO) and Visual-Inertial Navigation systems.

> **Scope Statement:** This repository provides a complete **IMU sensor data analysis, digital filtering, and visualization tool**, accompanied by in-depth technical research on **Kalman Filtering (KF, EKF, ESKF)**, **Multi-State Constraint Kalman Filter (MSCKF)**, and **PlotJuggler integration**. It is **not** a complete VIO or MSCKF state estimation implementation.

---

## 1. Objectives

1. **IMU Data Infrastructure & Validation (`src/data_loader.py`)**:
   - Load timestamped 6-axis IMU measurements (`timestamp, ax, ay, az, gx, gy, gz`).
   - Automatically detect and normalize both the standard VIO CSV format and the **ASL ETH Zurich EuRoC MAV** dataset format (`#timestamp [ns], w_RS_S_x [rad s^-1], ...`).
   - Validate schema, detect missing/corrupted values (`raise`, `drop`, or `interpolate` policies), verify timestamp monotonicity, and estimate sampling frequency.
2. **IMU Statistical, Timing & Noise Analysis (`src/imu_analysis.py`, `src/statistics.py`)**:
   - Compute per-axis and 3D-norm (`accel_norm`, `gyro_norm`) statistics: mean, standard deviation, min, median, max, RMS, and peak-to-peak.
   - Estimate high-frequency white noise standard deviation ($\hat{\sigma}_{\text{noise}} = \text{std}(\Delta x)/\sqrt{2}$) and continuous-time spectral noise density ($\sigma_d = \hat{\sigma}_{\text{noise}}/\sqrt{f_s}$) in $\text{m/s}^2/\sqrt{\text{Hz}}$ and $\text{rad/s}/\sqrt{\text{Hz}}$.
   - Inspect sampling intervals ($\Delta t$), clock jitter, and dropped-measurement timestamp gaps.
3. **Digital Signal Filtering (`src/filtering.py`)**:
   - Implement configurable **Moving Average** (`centered` and `causal` modes) and **Butterworth Low-Pass** (`zero_phase` via `sosfiltfilt` and causal via `sosfilt`) filters with strict Nyquist cutoff validation.
   - Quantify raw-versus-filtered residual RMS, high-frequency noise reduction percentage, and signal correlation.
4. **Engineering Visualization (`src/visualization.py` & PlotJuggler)**:
   - Generate publication-ready Matplotlib figures in `plots/`.
   - Export PlotJuggler-compatible comparison CSVs and a pre-configured PlotJuggler layout (`data/samples/plotjuggler_vio_layout.xml`).

---

## 2. Software Architecture

```text
viodataanalyzer/
|-- .venv/                                  # Dedicated Python 3.11.9 virtual environment
|-- data/
|   |-- raw/                                # Directory for raw external datasets (e.g., EuRoC MAV)
|   |-- processed/                          # Filtered IMU CSV outputs
|   |   |-- imu_filtered_moving_average.csv
|   |   |-- imu_filtered_butterworth.csv
|   |-- samples/                            # Synthetic development & PlotJuggler sample files
|       |-- README.md
|       |-- synthetic_imu.csv
|       |-- synthetic_euroc_imu.csv
|       |-- plotjuggler_imu_comparison.csv
|       |-- plotjuggler_vio_layout.xml
|-- src/
|   |-- __init__.py                         # Package initialization & Matplotlib cache check
|   |-- main.py                             # CLI entry point & pipeline orchestration
|   |-- data_loader.py                      # CSV & EuRoC MAV loader, validator, synthetic generator
|   |-- imu_analysis.py                     # Sampling interval, dropout gap, & IMU summary analysis
|   |-- statistics.py                       # Descriptive & white-noise density calculations
|   |-- filtering.py                        # Moving Average & Butterworth LPF + comparison metrics
|   |-- visualization.py                    # Matplotlib time-series, interval, & filter plots
|-- tests/
|   |-- __init__.py
|   |-- test_data_loader.py                 # 9 unit tests for loading, validation, & edge cases
|   |-- test_filtering.py                   # 5 unit tests for Moving Average & Butterworth filters
|   |-- test_statistics.py                  # 6 unit tests for statistics, intervals, & plotting
|-- plots/
|   |-- accelerometer_timeseries.png
|   |-- gyroscope_timeseries.png
|   |-- sampling_intervals.png
|   |-- imu_statistical_distributions.png
|   |-- filtering_comparison_accel.png
|   |-- filtering_comparison_gyro.png
|-- docs/
|   |-- DEVELOPMENT_LOG.md                  # Chronological engineering log across Phases 1-7
|   |-- KALMAN_FILTERS.md                   # KF, EKF, ESKF & IMU kinematics mathematical research
|   |-- MSCKF_RESEARCH.md                   # MSCKF state cloning, nullspace projection & VIO fusion
|   |-- PLOTJUGGLER_RESEARCH.md             # PlotJuggler architecture, Windows build, & plugin study
|-- requirements.txt
|-- .gitignore
|-- README.md
```

---

## 3. Technologies & Dependencies

- **Operating System:** Windows 11 (`10.0.26300`)
- **Python Version:** Python `3.11.9`
- **Dependencies (`requirements.txt`):**
  - `numpy==1.26.4`
  - `pandas==2.2.3`
  - `scipy==1.14.1`
  - `matplotlib==3.9.4`
  - `pytest==8.4.2`
- **External Visualization:** PlotJuggler (`>= 3.x`)

---

## 4. Installation

```powershell
# 1. Create the Python 3.11 virtual environment
py -3.11 -m venv .venv

# 2. Activate in PowerShell
.\.venv\Scripts\Activate.ps1

# 3. Verify Python and pip versions
python --version
python -m pip --version

# 4. Install controlled dependencies
python -m pip install -r requirements.txt
```

---

## 5. Usage

### Launch the Interactive Localhost Web Dashboard (Recommended for Demos)
```powershell
python -m src.web_app --port 8080
# or via main CLI:
python -m src.main --serve --port 8080
```
Then open **`http://127.0.0.1:8080`** in your browser to interactively tune filters, inspect PSD & Allan Deviation curves, run Attitude ESKF + EuRoC Ground-Truth RMSE, test the **Multi-Packet Field Grid** and **Packet Grid Logger**, and compare datasets.

### Run the Complete Analysis, Filtering, and Visualization Pipeline
```powershell
python -m src.main
```

### Command-Line Options
```powershell
# Run only environment verification
python -m src.main --verify-only

# Analyze a specific CSV (Standard, EuRoC MAV, or TUM-VI format) with custom filter parameters
python -m src.main --input data/raw/euroc_V1_01_easy_imu0.csv --ma-window 15 --bw-cutoff 8.0 --bw-order 4 --prefix euroc

# Compare multiple IMU datasets side-by-side
python -m src.main --compare data/samples/synthetic_imu.csv data/raw/euroc_V1_01_easy_imu0.csv

# Stream IMU + ESKF telemetry as live UDP JSON packets to PlotJuggler 4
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

### 6.2 EuRoC MAV IMU CSV Format (`dataset_format="euroc"` or `"auto"`)
Compatible with `mav0/imu0/data.csv` from the [ETH Zurich ASL EuRoC MAV Dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/):
```text
#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]
```
> **Note on Synthetic Data:** The files in `data/samples/` (`synthetic_imu.csv`, `synthetic_euroc_imu.csv`, `plotjuggler_imu_comparison.csv`) are **deterministic synthetic simulations** generated for testing and development. They must never be represented as real physical sensor recordings.

---

## 7. Example Output

```text
========================================================================
IMU SENSOR DATA ANALYSIS SUMMARY
========================================================================
Samples              : 2001 (10.0000 s)
Estimated Rate (med) : 199.973 Hz (median dt = 5.0007 ms)
Mean Rate            : 200.000 Hz (mean dt   = 5.0000 ms)
Interval Jitter (std): 27.82 us (0.556% of median dt)
Min / Max dt         : 4.9062 ms / 5.0821 ms
Detected Gaps        : 0 (est. missing samples: 0)
Mean Accel Vector |g|: 9.8456 m/s^2
------------------------------------------------------------------------
Per-Axis Statistical & Noise Summary:
             unit      mean       std       min       max       rms  high_freq_noise_std  noise_density
axis                                                                                                   
ax          m/s^2   0.03148   0.59828  -1.19367   1.17482   0.59896              0.07905        0.00559
ay          m/s^2  -0.01859   0.45265  -0.98326   0.89937   0.45292              0.08088        0.00572
az          m/s^2   9.84557   0.29347   9.22484  10.45375   9.84994              0.08143        0.00576
accel_norm  m/s^2   9.87417   0.29315   9.27935  10.49373   9.87852              0.08176        0.00578
gx          rad/s   0.00480   0.24826  -0.37848   0.41455   0.24825              0.01569        0.00111
gy          rad/s  -0.00418   0.17696  -0.29008   0.30041   0.17697              0.01483        0.00105
gz          rad/s   0.00300   0.35323  -0.52816   0.52823   0.35315              0.01520        0.00108
gyro_norm   rad/s   0.44729   0.13266   0.09955   0.62029   0.46654              0.01494        0.00106
========================================================================
```

---

## 8. Testing

Run the full automated test suite with Pytest:

```powershell
python -m pytest -v
```
- **31 unit tests** across `tests/test_data_loader.py`, `tests/test_statistics.py`, `tests/test_filtering.py`, `tests/test_advanced_modules.py`, and `tests/test_phase9_features.py` validate normal operation, edge cases, and the localhost web API.

---

## 9. Limitations

1. **Sensor Analysis Only (Not a Complete VIO Estimator):** This tool inspects, validates, and filters IMU time-series data. It does not perform 6-DoF strapdown trajectory integration, camera feature tracking, or EKF/MSCKF state estimation.
2. **Digital Filtering Trade-offs in VIO:**
   - Zero-phase Butterworth filtering (`sosfiltfilt`) is non-causal (offline only).
   - Causal IIR/FIR filtering introduces group delay and phase distortion that can degrade camera-IMU temporal alignment if applied naively inside a closed-loop VIO estimator.
3. **White Noise Approximation:** The first-difference noise estimator ($\text{std}(\Delta x)/\sqrt{2}$) characterizes short-term white noise ($\sigma_a, \sigma_g$); full bias instability and rate random walk characterization require multi-hour static logs analyzed via Allan Deviation.

---

## 10. Current Implementation Status

- [x] **Phase 1: Environment & Project Structure** — Completed & Verified
- [x] **Phase 2: Data Infrastructure (Standard & EuRoC CSV Loader + Synthetic Data)** — Completed & Verified
- [x] **Phase 3: IMU Data Analysis, Statistics & Visualization** — Completed & Verified
- [x] **Phase 4: Signal Filtering (Moving Average & Butterworth LPF)** — Completed & Verified
- [x] **Phase 5: PlotJuggler Investigation, Sample Export & Layout XML** — Completed & Documented
- [x] **Phase 6: Kalman Filter (KF/EKF/ESKF) & MSCKF Research Documentation** — Completed & Documented
- [x] **Phase 7: Final Testing, Architecture Review & Technical Summary** — Completed & Verified
