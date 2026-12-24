# Synthetic Sample Datasets (`data/samples/`)

> **IMPORTANT DISCLAIMER:** All CSV datasets in this `data/samples/` directory are **100% synthetic (mathematically simulated)** sensor datasets created for software development, debugging, PlotJuggler visualization testing, and automated unit testing. They are **not** real-world physical IMU recordings.

---

## 1. Files

### `synthetic_imu.csv` (Standard VIO CSV Format)
- **Duration:** `10.0` seconds (`2001` samples)
- **Nominal Sampling Frequency:** `200.0 Hz` ($\Delta t = 5.0\text{ ms}$, with simulated $\sigma = 20\ \mu\text{s}$ Gaussian clock jitter)
- **Random Seed:** `42` (`numpy.random.default_rng(42)`)
- **Columns:**
  - `timestamp`: Elapsed time in seconds (`s`)
  - `ax`, `ay`, `az`: Synthetic 3-axis accelerometer measurements in $\text{m/s}^2$ (includes $g = 9.80665\text{ m/s}^2$ on `az`, multi-frequency sinusoidal motion, constant bias, and Gaussian white noise $\sigma_a = 0.08\text{ m/s}^2$)
  - `gx`, `gy`, `gz`: Synthetic 3-axis gyroscope measurements in $\text{rad/s}$ (includes sinusoidal angular motion, constant bias, and Gaussian white noise $\sigma_g = 0.015\text{ rad/s}$)

### `synthetic_euroc_imu.csv` (EuRoC MAV Dataset Format)
- Contains the exact same synthetic trajectory formatted according to the ASL ETH Zurich **EuRoC MAV** (`mav0/imu0/data.csv`) specification:
  - `#timestamp [ns]`: 64-bit integer nanoseconds (`1403636580000000000` base epoch + offset in ns)
  - `w_RS_S_x [rad s^-1]`, `w_RS_S_y [rad s^-1]`, `w_RS_S_z [rad s^-1]`: 3-axis gyroscope ($\text{rad/s}$)
  - `a_RS_S_x [m s^-2]`, `a_RS_S_y [m s^-2]`, `a_RS_S_z [m s^-2]`: 3-axis accelerometer ($\text{m/s}^2$)
