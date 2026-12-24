# Multi-State Constraint Kalman Filter (MSCKF) for Visual-Inertial Odometry

> **Scope & Implementation Status Distinction:**
> - **Actually Implemented Functionality (in `src/`):** IMU data loading (Standard & EuRoC MAV formats), sampling interval & dropout diagnostics, axis statistics & white noise density estimation, Moving Average & Butterworth low-pass filtering, and diagnostic plotting.
> - **Theoretical Research (this document):** Mathematical architecture of the Multi-State Constraint Kalman Filter (MSCKF) (Mourikis & Roumeliotis, 2007), sliding-window camera state cloning, multi-view geometric feature constraints, left-nullspace marginalization, and camera-IMU sensor fusion.
> - **Not Implemented:** This repository does **not** implement visual feature tracking, camera pose cloning, or an MSCKF state estimator.

---

## 1. Motivation: Why MSCKF in Visual-Inertial Odometry?

In classical EKF-SLAM, both the current IMU state $\mathbf{x}_I$ and all $M$ observed 3D visual landmarks $\{{}^G\mathbf{p}_{f_1}, \dots, {}^G\mathbf{p}_{f_M}\}$ are included in the Kalman filter state vector:
- **EKF-SLAM Computational Complexity:** $\mathcal{O}((15 + 3M)^2)$ memory and $\mathcal{O}((15 + 3M)^3)$ update cost, which rapidly becomes intractable when tracking hundreds of visual features per frame.

**Mourikis & Roumeliotis (2007)** introduced the **Multi-State Constraint Kalman Filter (MSCKF)** to solve this bottleneck:
- Instead of adding 3D feature positions to the state vector, MSCKF maintains a **sliding window of $N$ historical camera poses (clones)** in the state vector.
- A 3D feature tracked across $M_j \ge 2$ camera clones defines a multi-view geometric constraint linking all $M_j$ poses without keeping the 3D landmark in the filter state.
- **MSCKF Computational Complexity:** Linear in the number of features, $\mathcal{O}(M)$, and cubic only in the sliding window size $N$ (typically $N \in [10, 30]$).

---

## 2. MSCKF Augmented State Vector and Covariance

### 2.1 State Vector Formulation

At time step $k$, the MSCKF nominal state vector $\hat{\mathbf{x}}_k$ and error-state vector $\delta\mathbf{x}_k \in \mathbb{R}^{15 + 6N}$ consist of the current 15-DoF IMU state and $N$ historical camera pose clones:

$$
\delta\mathbf{x}_k = \begin{bmatrix}
\delta\mathbf{x}_{I,k}^\top & \delta\mathbf{x}_{C_1}^\top & \delta\mathbf{x}_{C_2}^\top & \cdots & \delta\mathbf{x}_{C_N}^\top
\end{bmatrix}^\top \in \mathbb{R}^{15 + 6N}
$$

where:
- $\delta\mathbf{x}_{I,k} = \begin{bmatrix} \delta\boldsymbol{\theta}_I^\top & \delta\mathbf{p}_I^\top & \delta\mathbf{v}_I^\top & \delta\mathbf{b}_g^\top & \delta\mathbf{b}_a^\top \end{bmatrix}^\top \in \mathbb{R}^{15}$ is the active IMU error state.
- $\delta\mathbf{x}_{C_i} = \begin{bmatrix} \delta\boldsymbol{\theta}_{C_i}^\top & \delta\mathbf{p}_{C_i}^\top \end{bmatrix}^\top \in \mathbb{R}^6$ is the 6-DoF error state (orientation and position in $\{G\}$) of the $i$-th cloned camera pose at image capture time $t_i$.

### 2.2 Augmented Covariance Matrix

$$
\mathbf{P}_k = \begin{bmatrix}
\mathbf{P}_{II,k} & \mathbf{P}_{IC,k} \\
\mathbf{P}_{IC,k}^\top & \mathbf{P}_{CC,k}
\end{bmatrix} \in \mathbb{R}^{(15 + 6N) \times (15 + 6N)}
$$

During high-rate IMU propagation (e.g., $200\text{ Hz}$), only $\mathbf{P}_{II}$ and the cross-covariance $\mathbf{P}_{IC}$ are updated:

$$
\mathbf{P}_{k+1|k} = \begin{bmatrix}
\boldsymbol{\Phi}_k \mathbf{P}_{II,k} \boldsymbol{\Phi}_k^\top + \mathbf{Q}_{d,k} & \boldsymbol{\Phi}_k \mathbf{P}_{IC,k} \\
\mathbf{P}_{IC,k}^\top \boldsymbol{\Phi}_k^\top & \mathbf{P}_{CC,k}
\end{bmatrix}
$$

### 2.3 State Augmentation (Stochastic Cloning) When a New Image Arrives

When a camera image is captured at time $t_k$, a new camera pose clone $\hat{\mathbf{x}}_{C_{N+1}}$ is computed from the current IMU pose using the calibrated camera-to-IMU extrinsic transform $\left({}^C_I\mathbf{q},\; {}^I\mathbf{p}_C\right)$:

$$
{}^{C_{N+1}}_G\hat{\mathbf{q}} = {}^C_I\mathbf{q} \otimes {}^I_G\hat{\mathbf{q}}_k, \qquad {}^G\hat{\mathbf{p}}_{C_{N+1}} = {}^G\hat{\mathbf{p}}_{I,k} + \mathbf{C}({}^I_G\hat{\mathbf{q}}_k)^\top {}^I\mathbf{p}_C
$$

The covariance matrix expands from $(15+6N)$ to $(15+6(N+1))$ via the cloning Jacobian $\mathbf{J}_{\text{clone}} \in \mathbb{R}^{6 \times (15+6N)}$:

$$
\mathbf{P}_k \leftarrow \begin{bmatrix} \mathbf{I}_{15+6N} \\ \mathbf{J}_{\text{clone}} \end{bmatrix} \mathbf{P}_k \begin{bmatrix} \mathbf{I}_{15+6N} \\ \mathbf{J}_{\text{clone}} \end{bmatrix}^\top
$$

---

## 3. Camera Measurement Model and Nullspace Projection

### 3.1 Perspective Projection Model

Consider a 3D static feature $f_j$ at global position ${}^G\mathbf{p}_{f_j} \in \mathbb{R}^3$ observed in $M_j$ cloned camera frames $i \in \mathcal{S}_j$. Its coordinates in camera frame $\{C_i\}$ are:

$$
{}^{C_i}\mathbf{p}_{f_j} = \begin{bmatrix} X_i \\ Y_i \\ Z_i \end{bmatrix} = \mathbf{C}({}^{C_i}_G\mathbf{q}) \left( {}^G\mathbf{p}_{f_j} - {}^G\mathbf{p}_{C_i} \right)
$$

The normalized pinhole camera observation $\mathbf{z}_{i,j} \in \mathbb{R}^2$ is:

$$
\mathbf{z}_{i,j} = \frac{1}{Z_i} \begin{bmatrix} X_i \\ Y_i \end{bmatrix} + \mathbf{n}_{i,j}, \qquad \mathbf{n}_{i,j} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{pix}}^2 \mathbf{I}_2)
$$

### 3.2 Multi-View Triangulation and Linearized Feature Residual

When feature $f_j$ leaves the camera field of view (or the oldest clone is marginalized), its 3D position ${}^G\hat{\mathbf{p}}_{f_j}$ is triangulated from all $M_j$ camera observations via Gauss-Newton optimization.

Stacking the reprojection residuals $\mathbf{r}_{i,j} = \mathbf{z}_{i,j} - \hat{\mathbf{z}}_{i,j}$ across all $M_j$ views gives the $2M_j \times 1$ residual vector:

$$
\mathbf{r}_j \approx \mathbf{H}_{\mathbf{x}, j} \delta\mathbf{x} + \mathbf{H}_{f, j} \delta{}^G\mathbf{p}_{f_j} + \mathbf{n}_j
$$

where:
- $\mathbf{H}_{\mathbf{x}, j} \in \mathbb{R}^{2M_j \times (15+6N)}$ is the Jacobian with respect to the sliding-window camera poses.
- $\mathbf{H}_{f, j} \in \mathbb{R}^{2M_j \times 3}$ is the Jacobian with respect to the 3D feature error $\delta{}^G\mathbf{p}_{f_j} \in \mathbb{R}^3$.

### 3.3 Left-Nullspace Projection (Eliminating $\delta{}^G\mathbf{p}_{f_j}$)

Because $\delta{}^G\mathbf{p}_{f_j}$ is correlated with $\delta\mathbf{x}$, we cannot treat $\mathbf{H}_{f, j} \delta{}^G\mathbf{p}_{f_j}$ as independent white noise. Instead, MSCKF projects $\mathbf{r}_j$ onto the **left nullspace** of $\mathbf{H}_{f, j}$.

Let $\mathbf{A}_j \in \mathbb{R}^{2M_j \times (2M_j - 3)}$ be a matrix whose columns form an orthonormal basis for the left nullspace of $\mathbf{H}_{f, j}$ (computed via QR decomposition of $\mathbf{H}_{f, j}$), satisfying:

$$
\mathbf{A}_j^\top \mathbf{H}_{f, j} = \mathbf{0}_{(2M_j - 3) \times 3}, \qquad \mathbf{A}_j^\top \mathbf{A}_j = \mathbf{I}_{2M_j - 3}
$$

Multiplying $\mathbf{r}_j$ on the left by $\mathbf{A}_j^\top$ eliminates the unknown feature error $\delta{}^G\mathbf{p}_{f_j}$ completely:

$$
\mathbf{r}_{o, j} = \mathbf{A}_j^\top \mathbf{r}_j = \mathbf{A}_j^\top \mathbf{H}_{\mathbf{x}, j} \delta\mathbf{x} + \mathbf{A}_j^\top \mathbf{n}_j = \mathbf{H}_{o, j} \delta\mathbf{x} + \mathbf{n}_{o, j}
$$

with projected measurement covariance $\mathbf{R}_{o, j} = \sigma_{\text{pix}}^2 \mathbf{I}_{2M_j - 3}$. This residual $\mathbf{r}_{o, j}$ is a valid linear Kalman filter measurement on the state $\delta\mathbf{x}$!

---

## 4. Camera-IMU Sensor Fusion Architecture

```mermaid
flowchart LR
    subgraph Sensors["Sensor Front-End"]
        IMU["6-Axis IMU (200 Hz)\nω_m, a_m"]
        CAM["Camera (20-30 Hz)\nImages"]
    end

    subgraph Preproc["VIO Data Analyzer Scope (Implemented)"]
        QA["Timestamp & Jitter Analysis\nNoise Density Estimation\nDigital Filtering Inspection"]
    end

    subgraph Estimator["MSCKF Estimator (Theoretical Research Scope)"]
        Prop["IMU State & Covariance\nPropagation (RK4 / ESKF)"]
        Clone["Stochastic Camera\nPose Cloning"]
        Track["KLT / Descriptor\nFeature Tracking"]
        Null["Triangulation & Left-Nullspace\nProjection (A_j^T r_j = H_o δx)"]
        Update["QR-Compressed EKF\nMeasurement Update"]
    end

    IMU --> QA
    IMU --> Prop
    CAM --> Track
    CAM --> Clone
    Prop --> Clone
    Clone --> Null
    Track --> Null
    Null --> Update
    Update --> Prop
```

---

## 5. Advantages and Limitations of MSCKF

### 5.1 Advantages
1. **Computational Efficiency ($\mathcal{O}(M)$ in Features):** Can process ratusan of tracked visual features per frame on embedded CPUs without quadratic growth in state dimension.
2. **No Feature Initialization Delay:** Unlike EKF-SLAM, which struggles with inverse-depth initialization for low-parallax features, MSCKF waits until a feature track completes (or spans multiple views) before triangulating.
3. **Statistical Consistency (with FEJ / Observability Constraints):** When paired with First-Estimates Jacobians (FEJ) or Observability-Constrained (OC-MSCKF) modifications (Huang et al., 2010), MSCKF preserves the four unobservable directions of VIO (global 3D translation and yaw around gravity).

### 5.2 Limitations
1. **No Persistent Map / Loop Closure:** Once a feature is marginalized and its observing camera clones slide out of the window, the feature is forgotten. Re-observing a previous room does not bound long-term drift without an external pose graph or SLAM map (as in OpenVINS SLAM features or VINS-Mono).
2. **Delayed Update:** Features only constrain the state when their track terminates or reaches the maximum window length $N$, unless hybrid SLAM features are maintained alongside MSCKF features.
3. **Sensitivity to IMU Time Synchronization and Noise:** Because MSCKF relies on IMU integration to bridge poses across the sliding window, uncompensated IMU timestamp jitter, dropped packets, or miscalibrated noise densities ($\sigma_a, \sigma_g$) degrade triangulation and linearization accuracy—which is precisely why pre-flight IMU data analysis with **VIO Data Analyzer** is critical.

---

## 6. Bibliography

1. Mourikis, A. I., & Roumeliotis, S. I. (2007). "A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation." *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, Rome, Italy, pp. 3565–3572. https://doi.org/10.1109/ROBOT.2007.364024
2. Geneva, P., Eckenhoff, K., Lee, W., Yang, Y., & Huang, G. (2020). "OpenVINS: A Research Platform for Visual-Inertial Estimation." *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, Paris, France, pp. 4666–4672. https://docs.openvins.com/
3. Sun, K., Mohta, K., Pfrommer, B., Watterson, M., Liu, S., Mulgaonkar, Y., Taylor, C. J., & Kumar, V. (2018). "Robust Stereo Visual Inertial Odometry for Fast Autonomous Flight." *IEEE Robotics and Automation Letters (RA-L)*, 3(2), 965–972. https://doi.org/10.1109/LRA.2018.2793349
4. Huang, G. P., Mourikis, A. I., & Roumeliotis, S. I. (2010). "Observability-based Rules for Designing Consistent EKF SLAM Estimators." *The International Journal of Robotics Research (IJRR)*, 29(5), 502–528. https://doi.org/10.1177/0278364909353640
5. Burri, M., Nikolic, J., Gohl, P., Schneider, T., Rehder, J., Omari, S., Achtelik, M. W., & Siegwart, R. (2016). "The EuRoC micro aerial vehicle datasets." *The International Journal of Robotics Research (IJRR)*, 35(10), 1157–1163. https://projects.asl.ethz.ch/datasets/euroc-mav/
