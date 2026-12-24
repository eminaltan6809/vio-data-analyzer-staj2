# Sentetik Örnek Veri Setleri (`data/samples/`)

> **ÖNEMLİ UYARI:** Bu `data/samples/` dizinindeki tüm CSV veri setleri yazılım geliştirme, hata ayıklama, PlotJuggler görselleştirme testleri ve otomatik birim testleri için oluşturulmuş **%100 sentetik (matematiksel olarak simüle edilmiş)** sensör verileridir. Gerçek dünya fiziksel IMU kayıtları **değildir**.

---

## 1. Dosyalar

### `synthetic_imu.csv` (Standart VIO CSV Formatı)
- **Süre:** `10.0` saniye (`2001` örnek)
- **Nominal Örnekleme Frekansı:** `200.0 Hz` ($\Delta t = 5.0\text{ ms}$, simüle edilmiş $\sigma = 20\ \mu\text{s}$ Gauss saat jitter'ı ile)
- **Rastgelelik Tohumu (Seed):** `42` (`numpy.random.default_rng(42)`)
- **Sütunlar:**
  - `timestamp`: Saniye cinsinden geçen süre (`s`)
  - `ax`, `ay`, `az`: $\text{m/s}^2$ cinsinden sentetik 3 eksenli ivmeölçer ölçümleri (`az` üzerinde $g = 9.80665\text{ m/s}^2$, çok frekanslı sinüzoidal hareket, sabit bias ve Gauss beyaz gürültüsü $\sigma_a = 0.08\text{ m/s}^2$ içerir)
  - `gx`, `gy`, `gz`: $\text{rad/s}$ cinsinden sentetik 3 eksenli jiroskop ölçümleri (sinüzoidal açısal hareket, sabit bias ve Gauss beyaz gürültüsü $\sigma_g = 0.015\text{ rad/s}$ içerir)

### `synthetic_euroc_imu.csv` (EuRoC MAV Veri Seti Formatı)
- Aynı sentetik yörüngenin ASL ETH Zurich **EuRoC MAV** (`mav0/imu0/data.csv`) şartnamesine göre biçimlendirilmiş halidir:
  - `#timestamp [ns]`: 64-bit tam sayı nanosaniye (`1403636580000000000` temel epoch + ns cinsinden fark)
  - `w_RS_S_x [rad s^-1]`, `w_RS_S_y [rad s^-1]`, `w_RS_S_z [rad s^-1]`: 3 eksenli jiroskop ($\text{rad/s}$)
  - `a_RS_S_x [m s^-2]`, `a_RS_S_y [m s^-2]`, `a_RS_S_z [m s^-2]`: 3 eksenli ivmeölçer ($\text{m/s}^2$)
