# Kalman Filtering Fundamentals for Visual-Inertial Navigation (KF, EKF, ESKF)

> **Scope & Implementation Status Distinction:**
> - **Actually Implemented Functionality (in `src/`):** IMU CSV/EuRoC data loading (`src/data_loader.py`), sampling rate/jitter/dropout and noise density characterization (`src/imu_analysis.py`, `src/statistics.py`), Moving Average and Butterworth Low-Pass digital filtering (`src/filtering.py`), and time-series/statistical diagnostic plotting (`src/visualization.py`).
> - **Theoretical Research (this document):** Mathematical formulation of the Linear Kalman Filter (KF), Extended Kalman Filter (EKF), and Error-State Kalman Filter (ESKF) for 6-DoF IMU strapdown propagation and visual-inertial state estimation, and how empirical IMU noise statistics extracted by this tool parameterize these estimators.
> - **Planned / Future Implementation:** Full 15-state Error-State Kalman Filter (ESKF) and MSCKF visual-inertial estimator are outside the scope of the current sensor data analysis tool.

---

## 1. Linear Discrete-Time Kalman Filter (KF)

The Linear Kalman Filter (Kalman, 1960) is the minimum mean-square error (MMSE) recursive estimator for a linear dynamical system corrupted by zero-mean Gaussian white process and measurement noise.

### 1.1 State-Space Model

$$
\mathbf{x}_k = \mathbf{F}_{k-1} \mathbf{x}_{k-1} + \mathbf{B}_{k-1} \mathbf{u}_{k-1} + \mathbf{w}_{k-1}, \quad \mathbf{w}_{k-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_{k-1})
$$

$$
\mathbf{z}_k = \mathbf{H}_k \mathbf{x}_k + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_k)
$$

#### Symbol Definitions
| Symbol | Dimension | Description |
| :--- | :--- | :--- |
| $\mathbf{x}_k$ | $n \times 1$ | System state vector at discrete time step $k$ |
| $\mathbf{u}_{k-1}$ | $m \times 1$ | Control or exogenous input vector (e.g., IMU readings) |
| $\mathbf{z}_k$ | $p \times 1$ | Measurement / observation vector at step $k$ |
| $\mathbf{F}_{k-1}$ | $n \times n$ | State transition matrix from step $k-1$ to $k$ |
| $\mathbf{B}_{k-1}$ | $n \times m$ | Input-to-state control matrix |
| $\mathbf{H}_k$ | $p \times n$ | Observation / measurement matrix |
| $\mathbf{P}_k$ | $n \times n$ | State estimation error covariance matrix, $\mathbb{E}[(\mathbf{x}_k - \hat{\mathbf{x}}_k)(\mathbf{x}_k - \hat{\mathbf{x}}_k)^\top]$ |
| $\mathbf{Q}_{k-1}$ | $n \times n$ | Process noise covariance matrix ($\mathbf{Q}_{k-1} \succeq \mathbf{0}$) |
| $\mathbf{R}_k$ | $p \times p$ | Measurement noise covariance matrix ($\mathbf{R}_k \succ \mathbf{0}$) |

### 1.2 Prediction (Time Update) Step

Given prior posterior estimate $(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{P}_{k-1|k-1})$:

$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}_{k-1} \hat{\mathbf{x}}_{k-1|k-1} + \mathbf{B}_{k-1} \mathbf{u}_{k-1}
$$

$$
\mathbf{P}_{k|k-1} = \mathbf{F}_{k-1} \mathbf{P}_{k-1|k-1} \mathbf{F}_{k-1}^\top + \mathbf{Q}_{k-1}
$$

### 1.3 Measurement Update (Correction) Step

When measurement $\mathbf{z}_k$ arrives:

1. **Innovation (Measurement Residual):**
   $$
   \tilde{\mathbf{y}}_k = \mathbf{z}_k - \mathbf{H}_k \hat{\mathbf{x}}_{k|k-1}
   $$
2. **Innovation Covariance:**
   $$
   \mathbf{S}_k = \mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^\top + \mathbf{R}_k
   $$
3. **Optimal Kalman Gain:**
   $$
   \mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{H}_k^\top \mathbf{S}_k^{-1}
   $$
4. **Posterior State Update:**
   $$
   \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k \tilde{\mathbf{y}}_k
   $$
5. **Posterior Covariance Update (Joseph Stabilized Form):**
   $$
   \mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k) \mathbf{P}_{k|k-1} (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)^\top + \mathbf{K}_k \mathbf{R}_k \mathbf{K}_k^\top
   $$
   *(The Joseph form guarantees symmetry and positive semi-definiteness in finite-precision floating-point arithmetic.)*

---

## 2. Extended Kalman Filter (EKF)

3D rigid-body kinematics and perspective camera projections are non-linear:

$$
\mathbf{x}_k = f(\mathbf{x}_{k-1}, \mathbf{u}_{k-1}, \mathbf{w}_{k-1}), \qquad \mathbf{z}_k = h(\mathbf{x}_k, \mathbf{v}_k)
$$

The **Extended Kalman Filter (EKF)** linearizes $f(\cdot)$ and $h(\cdot)$ via first-order Taylor expansion around the current state estimate:

$$
\mathbf{F}_{k-1} = \left.\frac{\partial f}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k-1|k-1},\, \mathbf{u}_{k-1},\, \mathbf{0}}, \qquad \mathbf{G}_{k-1} = \left.\frac{\partial f}{\partial \mathbf{w}}\right|_{\hat{\mathbf{x}}_{k-1|k-1},\, \mathbf{u}_{k-1},\, \mathbf{0}}, \qquad \mathbf{H}_k = \left.\frac{\partial h}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k|k-1},\, \mathbf{0}}
$$

- **Prediction:**
  $$
  \hat{\mathbf{x}}_{k|k-1} = f(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{u}_{k-1}, \mathbf{0}), \qquad \mathbf{P}_{k|k-1} = \mathbf{F}_{k-1} \mathbf{P}_{k-1|k-1} \mathbf{F}_{k-1}^\top + \mathbf{G}_{k-1} \mathbf{Q}_{k-1} \mathbf{G}_{k-1}^\top
  $$
- **Limitations of Standard EKF on 3D Orientation ($SO(3)$):**
  - A unit quaternion $\mathbf{q} \in \mathbb{H}_1$ has 4 components subject to the unit-norm constraint $\|\mathbf{q}\|_2 = 1$ (3 degrees of freedom). Directly placing $\mathbf{q}$ in a standard additive EKF state vector leads to a singular $4 \times 4$ orientation covariance block and violates the unit-norm constraint during additive updates $\hat{\mathbf{q}}^+ = \hat{\mathbf{q}}^- + \Delta \mathbf{q}$.

---

## 3. Error-State Kalman Filter (ESKF / Indirect Kalman Filter)

To respect the manifold structure of $SO(3)$, modern VIO systems (including MSCKF, OpenVINS, and ROVIO) use the **Error-State Kalman Filter (ESKF)** (Trawny & Roumeliotis, 2005; Solà, 2017).

### 3.1 Nominal State vs. Error State

The ESKF separates the state into:
1. **Nominal IMU State $\hat{\mathbf{x}}_I \in \mathbb{R}^{16}$** (integrated non-linearly without noise):
   $$
   \hat{\mathbf{x}}_I = \begin{bmatrix} {}^I_G\hat{\mathbf{q}}^\top & {}^G\hat{\mathbf{p}}_I^\top & {}^G\hat{\mathbf{v}}_I^\top & \hat{\mathbf{b}}_g^\top & \hat{\mathbf{b}}_a^\top \end{bmatrix}^\top
   $$
   - ${}^I_G\hat{\mathbf{q}} \in \mathbb{H}_1$: Unit quaternion rotating vectors from global frame $\{G\}$ to IMU body frame $\{I\}$
   - ${}^G\hat{\mathbf{p}}_I \in \mathbb{R}^3$: IMU position in $\{G\}$ ($\text{m}$)
   - ${}^G\hat{\mathbf{v}}_I \in \mathbb{R}^3$: IMU velocity in $\{G\}$ ($\text{m/s}$)
   - $\hat{\mathbf{b}}_g \in \mathbb{R}^3$: Gyroscope bias ($\text{rad/s}$)
   - $\hat{\mathbf{b}}_a \in \mathbb{R}^3$: Accelerometer bias ($\text{m/s}^2$)

2. **Minimal Error State $\delta\mathbf{x}_I \in \mathbb{R}^{15}$** (estimated by the linear Kalman filter with covariance $\mathbf{P}_{II} \in \mathbb{R}^{15 \times 15}$):
   $$
   \delta\mathbf{x}_I = \begin{bmatrix} \delta\boldsymbol{\theta}^\top & \delta\mathbf{p}^\top & \delta\mathbf{v}^\top & \delta\mathbf{b}_g^\top & \delta\mathbf{b}_a^\top \end{bmatrix}^\top
   $$
   where $\delta\boldsymbol{\theta} \in \mathbb{R}^3$ is a small-angle 3D attitude error vector on the tangent space $\mathfrak{so}(3)$, related to the true quaternion via the multiplicative update:
   $$
   {}^I_G\mathbf{q} \approx \begin{bmatrix} \frac{1}{2}\delta\boldsymbol{\theta} \\ 1 \end{bmatrix} \otimes {}^I_G\hat{\mathbf{q}}
   $$

### 3.2 IMU Measurement Model & Strapdown Kinematics

A 6-axis MEMS IMU measures angular velocity $\boldsymbol{\omega}_m \in \mathbb{R}^3$ ($\text{rad/s}$) and specific force $\mathbf{a}_m \in \mathbb{R}^3$ ($\text{m/s}^2$) in the IMU frame $\{I\}$:

$$
\boldsymbol{\omega}_m(t) = {}^I\boldsymbol{\omega}(t) + \mathbf{b}_g(t) + \mathbf{n}_g(t), \qquad \mathbf{n}_g \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 \mathbf{I}_3)
$$

$$
\mathbf{a}_m(t) = \mathbf{C}({}^I_G\mathbf{q})\big({}^G\mathbf{a}(t) - {}^G\mathbf{g}\big) + \mathbf{b}_a(t) + \mathbf{n}_a(t), \qquad \mathbf{n}_a \sim \mathcal{N}(\mathbf{0}, \sigma_a^2 \mathbf{I}_3)
$$

$$
\dot{\mathbf{b}}_g(t) = \mathbf{n}_{wg}(t), \qquad \dot{\mathbf{b}}_a(t) = \mathbf{n}_{wa}(t)
$$

where $\mathbf{C}({}^I_G\mathbf{q}) \in SO(3)$ is the rotation matrix from $\{G\}$ to $\{I\}$, and ${}^G\mathbf{g} = [0, 0, -9.80665]^\top\ \text{m/s}^2$ is the global gravity vector.

### 3.3 Continuous-Time Error-State Linearized Dynamics

Linearizing around the nominal estimate $(\hat{\boldsymbol{\omega}} = \boldsymbol{\omega}_m - \hat{\mathbf{b}}_g,\; \hat{\mathbf{a}} = \mathbf{a}_m - \hat{\mathbf{b}}_a)$ yields:

$$
\delta\dot{\mathbf{x}}_I = \mathbf{F}_c \delta\mathbf{x}_I + \mathbf{G}_c \mathbf{n}_I
$$

with continuous-time Jacobian $\mathbf{F}_c \in \mathbb{R}^{15 \times 15}$:

$$
\mathbf{F}_c = \begin{bmatrix}
-\lfloor \hat{\boldsymbol{\omega}} \times \rfloor & \mathbf{0}_3 & \mathbf{0}_3 & -\mathbf{I}_3 & \mathbf{0}_3 \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{I}_3 & \mathbf{0}_3 & \mathbf{0}_3 \\
-\mathbf{C}({}^I_G\hat{\mathbf{q}})^\top \lfloor \hat{\mathbf{a}} \times \rfloor & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & -\mathbf{C}({}^I_G\hat{\mathbf{q}})^\top \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3
\end{bmatrix}
$$

where $\lfloor \mathbf{v} \times \rfloor$ denotes the $3 \times 3$ skew-symmetric cross-product matrix of $\mathbf{v} \in \mathbb{R}^3$.

---

## 4. Connection to VIO Data Analyzer Outputs

The metrics computed by **VIO Data Analyzer** in `src/imu_analysis.py` and `src/statistics.py` directly supply the diagonal entries and timing parameters required to initialize an ESKF/MSCKF:
1. **Sampling Interval $\Delta t$ & Jitter (`analyze_sampling_intervals`)**: Determines the state-transition discretization interval $\boldsymbol{\Phi}_k \approx \exp(\mathbf{F}_c \Delta t_k)$ and flags dropped IMU packets where larger integration steps must be taken.
2. **White Noise Density (`noise_density` in `src/statistics.py`)**: Estimates $\sigma_g$ ($\text{rad/s}/\sqrt{\text{Hz}}$) and $\sigma_a$ ($\text{m/s}^2/\sqrt{\text{Hz}}$), which populate the continuous-time IMU process noise covariance $\mathbf{Q}_c = \text{diag}(\sigma_g^2 \mathbf{I}_3, \sigma_a^2 \mathbf{I}_3, \sigma_{wg}^2 \mathbf{I}_3, \sigma_{wa}^2 \mathbf{I}_3)$.
3. **Gravity Magnitude Check (`gravity_magnitude_estimate`)**: Validates accelerometer scale factor and static initial pitch/roll alignment against $\|{}^G\mathbf{g}\| \approx 9.80665\ \text{m/s}^2$.

---

## 5. Bibliography

1. Kalman, R. E. (1960). "A New Approach to Linear Filtering and Prediction Problems." *Transactions of the ASME—Journal of Basic Engineering*, 82(Series D), 35–45. https://doi.org/10.1115/1.3662552
2. Trawny, N., & Roumeliotis, S. I. (2005). *Indirect Kalman Filter for 3D Attitude Estimation*. Technical Report 2005-002, Multiple Autonomous Robotic Systems Laboratory (MARS), University of Minnesota. http://mars.cs.umn.edu/tr/reports/Trawny05b.pdf
3. Solà, J. (2017). "Quaternion kinematics for the error-state Kalman filter." *arXiv preprint arXiv:1711.02508*. https://arxiv.org/abs/1711.02508
4. Barfoot, T. D. (2017). *State Estimation for Robotics*. Cambridge University Press. http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf
