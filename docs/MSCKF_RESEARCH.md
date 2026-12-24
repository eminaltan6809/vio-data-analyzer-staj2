# Görsel-Ataletsel Odometri için Çoklu-Durum Kısıtlı Kalman Filtresi (MSCKF)

> **Kapsam ve Uygulama Durumu Ayrımı:**
> - **Uygulanan İşlevsellik (`src/` içinde):** IMU veri yükleme (Standart, EuRoC MAV, TUM-VI, JSONL), örnekleme aralığı ve paket kaybı tanılama, eksen istatistikleri, PSD & Allan Variance gürültü yoğunluğu kestirimi, Moving Average / Butterworth / Notch / Medyan filtreleme, 6-durumlu Attitude ESKF, On-Manifold IMU Pre-integration ve localhost Web Paneli.
> - **Teorik Araştırma (bu belge):** Çoklu-Durum Kısıtlı Kalman Filtresinin (MSCKF) (Mourikis & Roumeliotis, 2007) matematiksel mimarisi, kayan pencere kamera durumu klonlama, çoklu bakış geometrik öznitelik kısıtları, sol-boş-uzay (left-nullspace) marjinalleştirme ve kamera-IMU sensör birleştirme.
> - **Uygulanmayan Kısım:** Bu depo görsel öznitelik takibi, kamera pozu klonlama veya tam bir MSCKF durum tahminleyicisi **uygulamaz**.

---

## 1. Motivasyon: Görsel-Ataletsel Odometride Neden MSCKF?

Klasik EKF-SLAM'de hem mevcut IMU durumu $\mathbf{x}_I$ hem de gözlemlenen tüm $M$ adet 3B görsel işaret noktası $\{{}^G\mathbf{p}_{f_1}, \dots, {}^G\mathbf{p}_{f_M}\}$ Kalman filtresi durum vektörüne eklenir:
- **EKF-SLAM Hesaplama Karmaşıklığı:** $\mathcal{O}((15 + 3M)^2)$ bellek ve $\mathcal{O}((15 + 3M)^3)$ güncelleme maliyeti; kare başına yüzlerce görsel öznitelik takip edildiğinde hızla hesaplanamaz hale gelir.

**Mourikis & Roumeliotis (2007)** bu darboğazı çözmek için **Multi-State Constraint Kalman Filter (MSCKF)** algoritmasını geliştirmiştir:
- 3B öznitelik konumlarını durum vektörüne eklemek yerine, MSCKF durum vektöründe **$N$ adet geçmiş kamera pozundan (klonlardan) oluşan kayan bir pencere** tutar.
- $M_j \ge 2$ kamera klonu boyunca takip edilen bir 3B öznitelik, 3B noktayı filtre durumunda tutmadan tüm $M_j$ pozunu birbirine bağlayan çoklu bakışlı geometrik bir kısıt tanımlar.
- **MSCKF Hesaplama Karmaşıklığı:** Öznitelik sayısına göre doğrusal ($\mathcal{O}(M)$) ve yalnızca kayan pencere boyutu $N$'ye göre kübiktir (tipik olarak $N \in [10, 30]$).

---

## 2. MSCKF Genişletilmiş Durum Vektörü ve Kovaryans

### 2.1 Durum Vektörü Formülasyonu

$k$ zaman adımında, MSCKF nominal durum vektörü $\hat{\mathbf{x}}_k$ ve hata-durum vektörü $\delta\mathbf{x}_k \in \mathbb{R}^{15 + 6N}$, mevcut 15-DoF IMU durumu ile $N$ adet geçmiş kamera poz klonundan oluşur:

$$
\delta\mathbf{x}_k = \begin{bmatrix}
\delta\mathbf{x}_{I,k}^\top & \delta\mathbf{x}_{C_1}^\top & \delta\mathbf{x}_{C_2}^\top & \cdots & \delta\mathbf{x}_{C_N}^\top
\end{bmatrix}^\top \in \mathbb{R}^{15 + 6N}
$$

Burada:
- $\delta\mathbf{x}_{I,k} = \begin{bmatrix} \delta\boldsymbol{\theta}_I^\top & \delta\mathbf{p}_I^\top & \delta\mathbf{v}_I^\top & \delta\mathbf{b}_g^\top & \delta\mathbf{b}_a^\top \end{bmatrix}^\top \in \mathbb{R}^{15}$ aktif IMU hata durumudur.
- $\delta\mathbf{x}_{C_i} = \begin{bmatrix} \delta\boldsymbol{\theta}_{C_i}^\top & \delta\mathbf{p}_{C_i}^\top \end{bmatrix}^\top \in \mathbb{R}^6$, $t_i$ görüntü yakalama anındaki $i$-inci klonlanmış kamera pozunun $\{G\}$ içindeki 6-DoF hata durumudur (yönelim ve konum).

### 2.2 Genişletilmiş Kovaryans Matrisi

$$
\mathbf{P}_k = \begin{bmatrix}
\mathbf{P}_{II,k} & \mathbf{P}_{IC,k} \\
\mathbf{P}_{IC,k}^\top & \mathbf{P}_{CC,k}
\end{bmatrix} \in \mathbb{R}^{(15 + 6N) \times (15 + 6N)}
$$

Yüksek hızlı IMU yayılımı (ör. $200\text{ Hz}$) sırasında yalnızca $\mathbf{P}_{II}$ ve çapraz kovaryans $\mathbf{P}_{IC}$ güncellenir:

$$
\mathbf{P}_{k+1|k} = \begin{bmatrix}
\boldsymbol{\Phi}_k \mathbf{P}_{II,k} \boldsymbol{\Phi}_k^\top + \mathbf{Q}_{d,k} & \boldsymbol{\Phi}_k \mathbf{P}_{IC,k} \\
\mathbf{P}_{IC,k}^\top \boldsymbol{\Phi}_k^\top & \mathbf{P}_{CC,k}
\end{bmatrix}
$$

### 2.3 Yeni Bir Görüntü Geldiğinde Durum Genişletme (Stokastik Klonlama)

$t_k$ anında bir kamera görüntüsü yakalandığında, kalibre edilmiş kamera-IMU dışsal dönüşümü $\left({}^C_I\mathbf{q},\; {}^I\mathbf{p}_C\right)$ kullanılarak mevcut IMU pozundan yeni bir kamera poz klonu $\hat{\mathbf{x}}_{C_{N+1}}$ hesaplanır:

$$
{}^{C_{N+1}}_G\hat{\mathbf{q}} = {}^C_I\mathbf{q} \otimes {}^I_G\hat{\mathbf{q}}_k, \qquad {}^G\hat{\mathbf{p}}_{C_{N+1}} = {}^G\hat{\mathbf{p}}_{I,k} + \mathbf{C}({}^I_G\hat{\mathbf{q}}_k)^\top {}^I\mathbf{p}_C
$$

Kovaryans matrisi klonlama Jakobiyeni $\mathbf{J}_{\text{clone}} \in \mathbb{R}^{6 \times (15+6N)}$ aracılığıyla $(15+6N)$'den $(15+6(N+1))$ boyutuna genişler:

$$
\mathbf{P}_k \leftarrow \begin{bmatrix} \mathbf{I}_{15+6N} \\ \mathbf{J}_{\text{clone}} \end{bmatrix} \mathbf{P}_k \begin{bmatrix} \mathbf{I}_{15+6N} \\ \mathbf{J}_{\text{clone}} \end{bmatrix}^\top
$$

---

## 3. Kamera Ölçüm Modeli ve Sol-Boş-Uzay İzdüşümü

### 3.1 Perspektif İzdüşüm Modeli

$M_j$ klonlanmış kamera karesinde ($i \in \mathcal{S}_j$) gözlemlenen küresel ${}^G\mathbf{p}_{f_j} \in \mathbb{R}^3$ konumundaki statik bir 3B öznitelik $f_j$'yi ele alalım. Kamera çerçevesi $\{C_i\}$ içindeki koordinatları:

$$
{}^{C_i}\mathbf{p}_{f_j} = \begin{bmatrix} X_i \\ Y_i \\ Z_i \end{bmatrix} = \mathbf{C}({}^{C_i}_G\mathbf{q}) \left( {}^G\mathbf{p}_{f_j} - {}^G\mathbf{p}_{C_i} \right)
$$

Normalize edilmiş iğne deliği (pinhole) kamera gözlemi $\mathbf{z}_{i,j} \in \mathbb{R}^2$:

$$
\mathbf{z}_{i,j} = \frac{1}{Z_i} \begin{bmatrix} X_i \\ Y_i \end{bmatrix} + \mathbf{n}_{i,j}, \qquad \mathbf{n}_{i,j} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{pix}}^2 \mathbf{I}_2)
$$

### 3.2 Çoklu Bakış Üçgenleme ve Doğrusallaştırılmış Öznitelik Artığı

$f_j$ özniteliği kamera görüş alanından çıktığında (veya en eski klon marjinalleştirildiğinde), 3B konumu ${}^G\hat{\mathbf{p}}_{f_j}$ tüm $M_j$ kamera gözlemlerinden Gauss-Newton optimizasyonu ile üçgenlenir.

Tüm $M_j$ bakış boyunca yeniden izdüşüm artıklarının $\mathbf{r}_{i,j} = \mathbf{z}_{i,j} - \hat{\mathbf{z}}_{i,j}$ istiflenmesi $2M_j \times 1$ boyutlu artık vektörünü verir:

$$
\mathbf{r}_j \approx \mathbf{H}_{\mathbf{x}, j} \delta\mathbf{x} + \mathbf{H}_{f, j} \delta{}^G\mathbf{p}_{f_j} + \mathbf{n}_j
$$

Burada:
- $\mathbf{H}_{\mathbf{x}, j} \in \mathbb{R}^{2M_j \times (15+6N)}$ kayan pencere kamera pozlarına göre Jakobiyendir.
- $\mathbf{H}_{f, j} \in \mathbb{R}^{2M_j \times 3}$ 3B öznitelik hatası $\delta{}^G\mathbf{p}_{f_j} \in \mathbb{R}^3$'ye göre Jakobiyendir.

### 3.3 Sol-Boş-Uzay İzdüşümü ($\delta{}^G\mathbf{p}_{f_j}$'nin Elenmesi)

$\delta{}^G\mathbf{p}_{f_j}$ durum hatası $\delta\mathbf{x}$ ile korelasyonlu olduğu için $\mathbf{H}_{f, j} \delta{}^G\mathbf{p}_{f_j}$ terimi bağımsız beyaz gürültü olarak ele alınamaz. Bunun yerine MSCKF, $\mathbf{r}_j$ vektörünü $\mathbf{H}_{f, j}$ matrisinin **sol boş uzayına (left nullspace)** izdüşürür.

Sütunları $\mathbf{H}_{f, j}$'nin sol boş uzayı için ortonormal bir taban oluşturan ($\mathbf{H}_{f, j}$'nin QR ayrıştırmasıyla hesaplanan) $\mathbf{A}_j \in \mathbb{R}^{2M_j \times (2M_j - 3)}$ matrisi şu koşulları sağlar:

$$
\mathbf{A}_j^\top \mathbf{H}_{f, j} = \mathbf{0}_{(2M_j - 3) \times 3}, \qquad \mathbf{A}_j^\top \mathbf{A}_j = \mathbf{I}_{2M_j - 3}
$$

$\mathbf{r}_j$'yi soldan $\mathbf{A}_j^\top$ ile çarpmak bilinmeyen öznitelik hatasını $\delta{}^G\mathbf{p}_{f_j}$ tamamen ortadan kaldırır:

$$
\mathbf{r}_{o, j} = \mathbf{A}_j^\top \mathbf{r}_j = \mathbf{A}_j^\top \mathbf{H}_{\mathbf{x}, j} \delta\mathbf{x} + \mathbf{A}_j^\top \mathbf{n}_j = \mathbf{H}_{o, j} \delta\mathbf{x} + \mathbf{n}_{o, j}
$$

İzdüşürülmüş ölçüm kovaryansı $\mathbf{R}_{o, j} = \sigma_{\text{pix}}^2 \mathbf{I}_{2M_j - 3}$ olur. Bu $\mathbf{r}_{o, j}$ artığı, $\delta\mathbf{x}$ durumu üzerinde geçerli bir doğrusal Kalman filtresi ölçümüdür!

---

## 4. Kamera-IMU Sensör Birleştirme Mimarisi

```mermaid
flowchart LR
    subgraph Sensors["Sensör Ön Ucu"]
        IMU["6 Eksenli IMU (200 Hz)\nω_m, a_m"]
        CAM["Kamera (20-30 Hz)\nGörüntüler"]
    end

    subgraph Preproc["VIO Data Analyzer Kapsamı (Uygulanan)"]
        QA["Zamanlama & Jitter Analizi\nGürültü Yoğunluğu Kestirimi\nDijital Filtre İncelemesi"]
    end

    subgraph Estimator["MSCKF Tahminleyicisi (Teorik Araştırma Kapsamı)"]
        Prop["IMU Durum & Kovaryans\nYayılımı (RK4 / ESKF)"]
        Clone["Stokastik Kamera\nPozu Klonlama"]
        Track["KLT / Tanımlayıcı\nÖznitelik Takibi"]
        Null["Üçgenleme & Sol-Boş-Uzay\nİzdüşümü (A_j^T r_j = H_o δx)"]
        Update["QR-Sıkıştırılmış EKF\nÖlçüm Güncellemesi"]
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

## 5. MSCKF'nin Avantajları ve Sınırlamaları

### 5.1 Avantajları
1. **Hesaplama Verimliliği (Özniteliklerde $\mathcal{O}(M)$):** Durum boyutunda karesel büyüme olmadan gömülü işlemcilerde kare başına yüzlerce takip edilen görsel özniteliği işleyebilir.
2. **Öznitelik Başlatma Gecikmesi Yok:** Düşük paralakslı öznitelikler için ters-derinlik başlatmasında zorlanan EKF-SLAM'in aksine MSCKF, üçgenlemeden önce bir öznitelik izinin tamamlanmasını (veya birden fazla bakışa yayılmasını) bekler.
3. **İstatistiksel Tutarlılık (FEJ / Gözlenebilirlik Kısıtları ile):** First-Estimates Jacobians (FEJ) veya Observability-Constrained (OC-MSCKF) modifikasyonları ile eşleştirildiğinde (Huang vd., 2010), VIO'nun dört gözlenemeyen yönünü (küresel 3B öteleme ve yerçekimi etrafındaki yaw açısı) korur.

### 5.2 Sınırlamaları
1. **Kalıcı Harita / Döngü Kapatma (Loop Closure) Yok:** Bir öznitelik marjinalleştirilip onu gözlemleyen kamera klonları pencereden çıktığında öznitelik unutulur. Harici bir poz grafiği veya SLAM haritası olmadan (OpenVINS SLAM öznitelikleri veya VINS-Mono'daki gibi) önceki bir odayı tekrar görmek uzun vadeli sürüklenmeyi sınırlamaz.
2. **Gecikmeli Güncelleme:** Hibrit SLAM öznitelikleri tutulmadıkça, öznitelikler yalnızca izleri sonlandığında veya maksimum pencere uzunluğu $N$'ye ulaştığında durumu kısıtlar.
3. **IMU Zaman Senkronizasyonu ve Gürültü Hassasiyeti:** MSCKF kayan penceredeki pozları birbirine bağlamak için IMU entegrasyonuna dayandığından, telafi edilmemiş IMU zaman damgası jitter'ı, düşen paketler veya yanlış kalibre edilmiş gürültü yoğunlukları ($\sigma_a, \sigma_g$) üçgenleme ve doğrusallaştırma doğruluğunu bozar—bu da **VIO Data Analyzer** ile uçuş öncesi IMU veri analizinin neden kritik olduğunu gösterir.

---

## 6. Kaynakça

1. Mourikis, A. I., & Roumeliotis, S. I. (2007). "A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation." *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, Roma, İtalya, s. 3565–3572. https://doi.org/10.1109/ROBOT.2007.364024
2. Geneva, P., Eckenhoff, K., Lee, W., Yang, Y., & Huang, G. (2020). "OpenVINS: A Research Platform for Visual-Inertial Estimation." *Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)*, Paris, Fransa, s. 4666–4672. https://docs.openvins.com/
3. Sun, K., Mohta, K., Pfrommer, B., Watterson, M., Liu, S., Mulgaonkar, Y., Taylor, C. J., & Kumar, V. (2018). "Robust Stereo Visual Inertial Odometry for Fast Autonomous Flight." *IEEE Robotics and Automation Letters (RA-L)*, 3(2), 965–972. https://doi.org/10.1109/LRA.2018.2793349
4. Huang, G. P., Mourikis, A. I., & Roumeliotis, S. I. (2010). "Observability-based Rules for Designing Consistent EKF SLAM Estimators." *The International Journal of Robotics Research (IJRR)*, 29(5), 502–528. https://doi.org/10.1177/0278364909353640
5. Burri, M., Nikolic, J., Gohl, P., Schneider, T., Rehder, J., Omari, S., Achtelik, M. W., & Siegwart, R. (2016). "The EuRoC micro aerial vehicle datasets." *The International Journal of Robotics Research (IJRR)*, 35(10), 1157–1163. https://projects.asl.ethz.ch/datasets/euroc-mav/
