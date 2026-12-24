# Görsel-Ataletsel Navigasyonda Kalman Filtreleri (KF, EKF, ESKF)

> **Kapsam ve Uygulama Durumu Ayrımı:**
> - **Uygulanan İşlevsellik (`src/` içinde):** IMU CSV/EuRoC/TUM-VI/JSONL veri yükleme (`src/data_loader.py`), örnekleme hızı/jitter/paket kaybı ve gürültü yoğunluğu karakterizasyonu (`src/imu_analysis.py`, `src/statistics.py`, `src/allan_variance.py`), Moving Average, Butterworth, Notch ve Medyan filtreleme (`src/filtering.py`), 6-durumlu Attitude ESKF & Strapdown Dead-Reckoning (`src/estimation.py`), On-Manifold IMU Pre-integration (`src/preintegration.py`) ve grafik üretimi (`src/visualization.py`).
> - **Teorik Araştırma (bu belge):** 6-DoF IMU strapdown yayılımı ve görsel-ataletsel durum kestirimi için Doğrusal Kalman Filtresi (KF), Genişletilmiş Kalman Filtresi (EKF) ve Hata-Durum Kalman Filtresinin (ESKF) matematiksel formülasyonu ve bu araç tarafından çıkarılan empirik IMU gürültü istatistiklerinin bu tahminleyicileri nasıl parametrelediği.
> - **Kapsam Dışı:** Tam 15-durumlu görsel-ataletsel MSCKF tahminleyicisi mevcut sensör veri analizi aracının kapsamı dışındadır.

---

## 1. Doğrusal Ayrık Zamanlı Kalman Filtresi (KF)

Doğrusal Kalman Filtresi (Kalman, 1960), sıfır ortalamalı Gauss beyaz süreç ve ölçüm gürültüsü ile bozulmuş doğrusal bir dinamik sistem için en küçük ortalama kare hata (MMSE) özyinelemeli tahminleyicisidir.

### 1.1 Durum-Uzayı Modeli

$$
\mathbf{x}_k = \mathbf{F}_{k-1} \mathbf{x}_{k-1} + \mathbf{B}_{k-1} \mathbf{u}_{k-1} + \mathbf{w}_{k-1}, \quad \mathbf{w}_{k-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_{k-1})
$$

$$
\mathbf{z}_k = \mathbf{H}_k \mathbf{x}_k + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_k)
$$

#### Sembol Tanımları
| Sembol | Boyut | Açıklama |
| :--- | :--- | :--- |
| $\mathbf{x}_k$ | $n \times 1$ | $k$ ayrık zaman adımındaki sistem durum vektörü |
| $\mathbf{u}_{k-1}$ | $m \times 1$ | Kontrol veya dışsal giriş vektörü (ör. IMU okumaları) |
| $\mathbf{z}_k$ | $p \times 1$ | $k$ adımındaki ölçüm / gözlem vektörü |
| $\mathbf{F}_{k-1}$ | $n \times n$ | $k-1$ adımından $k$ adımına durum geçiş matrisi |
| $\mathbf{B}_{k-1}$ | $n \times m$ | Girişten duruma kontrol matrisi |
| $\mathbf{H}_k$ | $p \times n$ | Gözlem / ölçüm matrisi |
| $\mathbf{P}_k$ | $n \times n$ | Durum kestirim hata kovaryans matrisi, $\mathbb{E}[(\mathbf{x}_k - \hat{\mathbf{x}}_k)(\mathbf{x}_k - \hat{\mathbf{x}}_k)^\top]$ |
| $\mathbf{Q}_{k-1}$ | $n \times n$ | Süreç gürültüsü kovaryans matrisi ($\mathbf{Q}_{k-1} \succeq \mathbf{0}$) |
| $\mathbf{R}_k$ | $p \times p$ | Ölçüm gürültüsü kovaryans matrisi ($\mathbf{R}_k \succ \mathbf{0}$) |

### 1.2 Öngörü (Zaman Güncelleme) Adımı

Önceki sonsal kestirim $(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{P}_{k-1|k-1})$ verildiğinde:

$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}_{k-1} \hat{\mathbf{x}}_{k-1|k-1} + \mathbf{B}_{k-1} \mathbf{u}_{k-1}
$$

$$
\mathbf{P}_{k|k-1} = \mathbf{F}_{k-1} \mathbf{P}_{k-1|k-1} \mathbf{F}_{k-1}^\top + \mathbf{Q}_{k-1}
$$

### 1.3 Ölçüm Güncelleme (Düzeltme) Adımı

$\mathbf{z}_k$ ölçümü geldiğinde:

1. **İnovasyon (Ölçüm Artığı):**
   $$
   \tilde{\mathbf{y}}_k = \mathbf{z}_k - \mathbf{H}_k \hat{\mathbf{x}}_{k|k-1}
   $$
2. **İnovasyon Kovaryansı:**
   $$
   \mathbf{S}_k = \mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^\top + \mathbf{R}_k
   $$
3. **Optimal Kalman Kazancı:**
   $$
   \mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{H}_k^\top \mathbf{S}_k^{-1}
   $$
4. **Sonsal Durum Güncellemesi:**
   $$
   \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k \tilde{\mathbf{y}}_k
   $$
5. **Sonsal Kovaryans Güncellemesi (Joseph Kararlı Biçimi):**
   $$
   \mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k) \mathbf{P}_{k|k-1} (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)^\top + \mathbf{K}_k \mathbf{R}_k \mathbf{K}_k^\top
   $$
   *(Joseph biçimi sonlu hassasiyetli kayan nokta aritmetiğinde simetriyi ve pozitif yarı-belirliliği garanti eder.)*

---

## 2. Genişletilmiş Kalman Filtresi (EKF)

3B katı cisim kinematiği ve perspektif kamera izdüşümleri doğrusal değildir:

$$
\mathbf{x}_k = f(\mathbf{x}_{k-1}, \mathbf{u}_{k-1}, \mathbf{w}_{k-1}), \qquad \mathbf{z}_k = h(\mathbf{x}_k, \mathbf{v}_k)
$$

**Genişletilmiş Kalman Filtresi (EKF)**, $f(\cdot)$ ve $h(\cdot)$ fonksiyonlarını mevcut durum kestirimi etrafında birinci dereceden Taylor açılımı ile doğrusallaştırır:

$$
\mathbf{F}_{k-1} = \left.\frac{\partial f}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k-1|k-1},\, \mathbf{u}_{k-1},\, \mathbf{0}}, \qquad \mathbf{G}_{k-1} = \left.\frac{\partial f}{\partial \mathbf{w}}\right|_{\hat{\mathbf{x}}_{k-1|k-1},\, \mathbf{u}_{k-1},\, \mathbf{0}}, \qquad \mathbf{H}_k = \left.\frac{\partial h}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k|k-1},\, \mathbf{0}}
$$

- **Öngörü:**
  $$
  \hat{\mathbf{x}}_{k|k-1} = f(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{u}_{k-1}, \mathbf{0}), \qquad \mathbf{P}_{k|k-1} = \mathbf{F}_{k-1} \mathbf{P}_{k-1|k-1} \mathbf{F}_{k-1}^\top + \mathbf{G}_{k-1} \mathbf{Q}_{k-1} \mathbf{G}_{k-1}^\top
  $$
- **3B Yönelim ($SO(3)$) Üzerinde Standart EKF Sınırlamaları:**
  - Birim kuaterniyon $\mathbf{q} \in \mathbb{H}_1$, birim norm kısıtına ($\|\mathbf{q}\|_2 = 1$) tabi 4 bileşene (3 serbestlik derecesine) sahiptir. $\mathbf{q}$'yu doğrudan standart toplamsal bir EKF durum vektörüne koymak tekil bir $4 \times 4$ yönelim kovaryans bloğuna yol açar ve toplamsal güncellemeler ($\hat{\mathbf{q}}^+ = \hat{\mathbf{q}}^- + \Delta \mathbf{q}$) sırasında birim norm kısıtını bozar.

---

## 3. Hata-Durum Kalman Filtresi (ESKF / Dolaylı Kalman Filtresi)

$SO(3)$ manifold yapısına saygı duymak için modern VIO sistemleri (MSCKF, OpenVINS ve ROVIO dahil) **Hata-Durum Kalman Filtresi (ESKF)** kullanır (Trawny & Roumeliotis, 2005; Solà, 2017).

### 3.1 Nominal Durum ve Hata Durumu

ESKF, durumu iki parçaya ayırır:
1. **Nominal IMU Durumu $\hat{\mathbf{x}}_I \in \mathbb{R}^{16}$** (gürültüsüz olarak doğrusal olmayan biçimde entegre edilir):
   $$
   \hat{\mathbf{x}}_I = \begin{bmatrix} {}^I_G\hat{\mathbf{q}}^\top & {}^G\hat{\mathbf{p}}_I^\top & {}^G\hat{\mathbf{v}}_I^\top & \hat{\mathbf{b}}_g^\top & \hat{\mathbf{b}}_a^\top \end{bmatrix}^\top
   $$
   - ${}^I_G\hat{\mathbf{q}} \in \mathbb{H}_1$: Küresel çerçeveden $\{G\}$ IMU gövde çerçevesine $\{I\}$ vektör döndüren birim kuaterniyon
   - ${}^G\hat{\mathbf{p}}_I \in \mathbb{R}^3$: $\{G\}$ içinde IMU konumu ($\text{m}$)
   - ${}^G\hat{\mathbf{v}}_I \in \mathbb{R}^3$: $\{G\}$ içinde IMU hızı ($\text{m/s}$)
   - $\hat{\mathbf{b}}_g \in \mathbb{R}^3$: Jiroskop bias'ı ($\text{rad/s}$)
   - $\hat{\mathbf{b}}_a \in \mathbb{R}^3$: İvmeölçer bias'ı ($\text{m/s}^2$)

2. **Minimal Hata Durumu $\delta\mathbf{x}_I \in \mathbb{R}^{15}$** ($\mathbf{P}_{II} \in \mathbb{R}^{15 \times 15}$ kovaryansı ile doğrusal Kalman filtresi tarafından kestirilir):
   $$
   \delta\mathbf{x}_I = \begin{bmatrix} \delta\boldsymbol{\theta}^\top & \delta\mathbf{p}^\top & \delta\mathbf{v}^\top & \delta\mathbf{b}_g^\top & \delta\mathbf{b}_a^\top \end{bmatrix}^\top
   $$
   Burada $\delta\boldsymbol{\theta} \in \mathbb{R}^3$, $\mathfrak{so}(3)$ teğet uzayı üzerinde küçük açılı 3B yönelim hata vektörüdür ve gerçek kuaterniyona çarpımsal güncelleme ile bağlanır:
   $$
   {}^I_G\mathbf{q} \approx \begin{bmatrix} \frac{1}{2}\delta\boldsymbol{\theta} \\ 1 \end{bmatrix} \otimes {}^I_G\hat{\mathbf{q}}
   $$

### 3.2 IMU Ölçüm Modeli ve Strapdown Kinematiği

6 eksenli bir MEMS IMU, IMU çerçevesi $\{I\}$ içinde açısal hız $\boldsymbol{\omega}_m \in \mathbb{R}^3$ ($\text{rad/s}$) ve özgül kuvvet $\mathbf{a}_m \in \mathbb{R}^3$ ($\text{m/s}^2$) ölçer:

$$
\boldsymbol{\omega}_m(t) = {}^I\boldsymbol{\omega}(t) + \mathbf{b}_g(t) + \mathbf{n}_g(t), \qquad \mathbf{n}_g \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 \mathbf{I}_3)
$$

$$
\mathbf{a}_m(t) = \mathbf{C}({}^I_G\mathbf{q})\big({}^G\mathbf{a}(t) - {}^G\mathbf{g}\big) + \mathbf{b}_a(t) + \mathbf{n}_a(t), \qquad \mathbf{n}_a \sim \mathcal{N}(\mathbf{0}, \sigma_a^2 \mathbf{I}_3)
$$

$$
\dot{\mathbf{b}}_g(t) = \mathbf{n}_{wg}(t), \qquad \dot{\mathbf{b}}_a(t) = \mathbf{n}_{wa}(t)
$$

Burada $\mathbf{C}({}^I_G\mathbf{q}) \in SO(3)$, $\{G\}$'den $\{I\}$'ye dönüşüm matrisi ve ${}^G\mathbf{g} = [0, 0, -9.80665]^\top\ \text{m/s}^2$ küresel yerçekimi vektörüdür.

### 3.3 Sürekli Zamanlı Hata-Durum Doğrusallaştırılmış Dinamikleri

Nominal kestirim $(\hat{\boldsymbol{\omega}} = \boldsymbol{\omega}_m - \hat{\mathbf{b}}_g,\; \hat{\mathbf{a}} = \mathbf{a}_m - \hat{\mathbf{b}}_a)$ etrafında doğrusallaştırma şunu verir:

$$
\delta\dot{\mathbf{x}}_I = \mathbf{F}_c \delta\mathbf{x}_I + \mathbf{G}_c \mathbf{n}_I
$$

Sürekli zamanlı Jakobiyen $\mathbf{F}_c \in \mathbb{R}^{15 \times 15}$:

$$
\mathbf{F}_c = \begin{bmatrix}
-\lfloor \hat{\boldsymbol{\omega}} \times \rfloor & \mathbf{0}_3 & \mathbf{0}_3 & -\mathbf{I}_3 & \mathbf{0}_3 \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{I}_3 & \mathbf{0}_3 & \mathbf{0}_3 \\
-\mathbf{C}({}^I_G\hat{\mathbf{q}})^\top \lfloor \hat{\mathbf{a}} \times \rfloor & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & -\mathbf{C}({}^I_G\hat{\mathbf{q}})^\top \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 \\
\mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3 & \mathbf{0}_3
\end{bmatrix}
$$

Burada $\lfloor \mathbf{v} \times \rfloor$, $\mathbf{v} \in \mathbb{R}^3$ vektörünün $3 \times 3$ çarpraz çarpım (skew-symmetric) matrisidir.

---

## 4. VIO Data Analyzer Çıktıları ile Bağlantısı

**VIO Data Analyzer** tarafından `src/imu_analysis.py`, `src/statistics.py` ve `src/allan_variance.py` içinde hesaplanan metrikler, bir ESKF/MSCKF filtresini başlatmak için gereken köşegen girdileri ve zamanlama parametrelerini doğrudan sağlar:
1. **Örnekleme Aralığı $\Delta t$ ve Jitter (`analyze_sampling_intervals`)**: Durum-geçiş ayrıklaştırma aralığını $\boldsymbol{\Phi}_k \approx \exp(\mathbf{F}_c \Delta t_k)$ belirler ve daha büyük entegrasyon adımlarının atılması gereken düşen IMU paketlerini işaretler.
2. **Beyaz Gürültü Yoğunluğu (`noise_density` & `export_kalibr_noise_params`)**: Sürekli zamanlı IMU süreç gürültü kovaryansı $\mathbf{Q}_c = \text{diag}(\sigma_g^2 \mathbf{I}_3, \sigma_a^2 \mathbf{I}_3, \sigma_{wg}^2 \mathbf{I}_3, \sigma_{wa}^2 \mathbf{I}_3)$ matrisini dolduran $\sigma_g$ ($\text{rad/s}/\sqrt{\text{Hz}}$) ve $\sigma_a$ ($\text{m/s}^2/\sqrt{\text{Hz}}$) değerlerini kestirir.
3. **Yerçekimi Büyüklüğü Kontrolü (`gravity_magnitude_estimate`)**: İvmeölçer ölçek faktörünü ve statik başlangıç roll/pitch hizalamasını $\|{}^G\mathbf{g}\| \approx 9.80665\ \text{m/s}^2$ değerine göre doğrular.

---

## 5. Kaynakça

1. Kalman, R. E. (1960). "A New Approach to Linear Filtering and Prediction Problems." *Transactions of the ASME—Journal of Basic Engineering*, 82(Series D), 35–45. https://doi.org/10.1115/1.3662552
2. Trawny, N., & Roumeliotis, S. I. (2005). *Indirect Kalman Filter for 3D Attitude Estimation*. Technical Report 2005-002, Multiple Autonomous Robotic Systems Laboratory (MARS), University of Minnesota. http://mars.cs.umn.edu/tr/reports/Trawny05b.pdf
3. Solà, J. (2017). "Quaternion kinematics for the error-state Kalman filter." *arXiv preprint arXiv:1711.02508*. https://arxiv.org/abs/1711.02508
4. Barfoot, T. D. (2017). *State Estimation for Robotics*. Cambridge University Press. http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf
