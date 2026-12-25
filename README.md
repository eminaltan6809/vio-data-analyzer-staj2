# Görsel-Ataletsel Navigasyon Veri Analizörü (VIO Data Analyzer)

Visual-Inertial Odometry (VIO) ve Görsel-Ataletsel Navigasyon sistemlerinde kullanılan Ataletsel Ölçüm Birimi (IMU) sensör verilerini yüklemek, doğrulamak, analiz etmek, filtrelemek, kestirim yapmak ve görselleştirmek için geliştirilmiş çapraz platform (Linux & Windows) Python `>= 3.11` mühendislik aracı.

> **Kapsam Beyanı:** Bu depo; **sensör telemetrisi, IMU veri kalitesi analizi, dijital filtreleme, yönelim/ön-entegrasyon tanılama ve PlotJuggler entegrasyon platformu** ile **Kalman Filtreleme (KF, EKF, ESKF)** ve **MSCKF** konularındaki teorik araştırmaları içerir. Tam bir görsel-ataletsel SLAM/MSCKF tahminleyicisi değildir.

---

## 1. Amaçlar ve Yetenekler

1. **Çoklu Format Veri Altyapısı (`src/data_loader.py`)**:
   - 6 eksenli IMU ölçümlerini (`timestamp, ax, ay, az, gx, gy, gz`) yükler ve doğrular.
   - **Standart CSV**, **ETH Zurich EuRoC MAV** (`#timestamp [ns], w_RS_S_x...`), **TUM-VI** ve **JSONL** telemetri kayıtlarını 64-bit tam sayı nanosaniye zaman damgası hassasiyetini koruyarak otomatik tanır.
   - Eksik/bozuk hücreleri (`raise`, `drop`, `interpolate`) yönetir, zaman damgası monotonluğunu denetler ve paket kaybına dayanıklı örnekleme frekansı kestirimi yapar.
2. **İstatistiksel, Spektral ve Stokastik Gürültü Analizi (`src/imu_analysis.py`, `src/statistics.py`, `src/spectral_analysis.py`, `src/allan_variance.py`)**:
   - Eksen bazlı ve 3B norm (`accel_norm`, `gyro_norm`) istatistikleri, örnekleme aralığı jitter'ı ($\Delta t$) ve kayıp paket (gap) sayısını hesaplar.
   - Welch Güç Spektral Yoğunluğu (PSD), baskın titreşim tepe frekansları, %95 güç bant genişliği tabanlı Butterworth kesim frekansı önerisi ve durağan segment tespiti yapar.
   - $O(N)$ Overlapping Allan Deviation (ADEV) eğrilerini hesaplar ve **Kalibr / OpenVINS** uyumlu gürültü yoğunluğu parametrelerini ($N, B, K$) dışa aktarır.
3. **Dijital Sinyal Filtreleme (`src/filtering.py`)**:
   - Yapılandırılabilir **Moving Average** (`centered` ve `causal`), **Butterworth Alçak Geçiren** (`sosfiltfilt` sıfır-fazlı ve `sosfilt` nedensel), **IIR Notch (Çentik)** ve **Medyan** filtreleri içerir.
   - Teorik geçirme bandı grup gecikmesi (*group delay*) ve empirik çapraz korelasyon gecikme analizini hesaplar.
4. **Kinematik, Attitude ESKF ve On-Manifold Pre-integration (`src/estimation.py`, `src/preintegration.py`)**:
   - 6-DoF Strapdown Dead-Reckoning sürüklenme (*drift*) gösterimi, Complementary Filter ve gerçek EuRoC `V1_01_easy` Ground-Truth verisiyle doğrulanmış (`4.08°` 3B eğim RMSE) 6-durumlu **Attitude Error-State Kalman Filter (ESKF)** sunar.
   - 20 Hz kamera anahtar kare aralıkları boyunca Forster tipi $SO(3)$ **On-Manifold IMU Pre-integration** ($\Delta\mathbf{R}, \Delta\mathbf{v}, \Delta\mathbf{p}$ + $9\times 9$ kovaryans yayılımı) hesaplar.
5. **Çoklu Paket Telemetri Izgarası, Grid Logger ve Localhost Web Paneli (`src/telemetry_grid.py`, `src/web_app.py`, `src/report_generator.py`)**:
   - **`MultiPacketFieldGrid`**: Heterojen paketlerden gelen en güncel alan değerlerini izleyen $N$ satırlı genişletilebilir izleme ızgarası.
   - **`PacketGridLogger`**: Tek bir paketten gelen çoklu alanları `paket.alan[indeks]` biçiminde satır satır loglayan, ASCII, CSV ve JSONL dışa aktarımına sahip kaydedici.
   - **İnteraktif Web Paneli (`http://127.0.0.1:8080`)**: Canlı filtre ayarlama, CSV yükleme, telemetri grid simülasyonu, PSD/ADEV inceleme, ESKF/Ground-Truth metrikleri ve çoklu veri seti kıyaslama (`src/comparator.py`) sunan harici bağımlılıksız localhost arayüzü.
6. **PlotJuggler 4 Entegrasyonu (`src/pj_bridge_streamer.py`, `scripts/pj_transforms/`, `extensions/plotjuggler_telemetry_grid/`)**:
   - Canlı UDP/JSON yayıncısı (`--stream-udp`), `# pj-script: python` Transform Editor betikleri, hazır XML yerleşim dosyası ve Linux (`.so`) / Windows (`.dll`) için çapraz platform C++17/Qt6 Toolbox eklenti kaynak paketi.

---

## 2. Yazılım Mimarisi

```text
viodataanalyzer/
|-- .github/workflows/ci.yml                # Otomatik Ubuntu + Windows CI (Python 3.11 & 3.12)
|-- data/
|   |-- raw/                                # Ham dış veri setleri (ör. EuRoC MAV)
|   |-- processed/                          # Filtrelenmiş CSV'ler, Grid Logger çıktıları, PlotJuggler CSV'leri
|   |-- samples/                            # Sentetik geliştirme CSV'leri ve PlotJuggler XML yerleşimi
|-- src/
|   |-- __init__.py                         # Paket başlatma ve Matplotlib önbellek ayarı
|   |-- main.py                             # Birleşik CLI (--serve, --compare, --stream-udp, pipeline)
|   |-- web_app.py                          # Localhost interaktif Web Paneli (stdlib HTTP sunucusu)
|   |-- data_loader.py                      # Standart, EuRoC MAV, TUM-VI & JSONL yükleyici + doğrulayıcı
|   |-- imu_analysis.py                     # Örnekleme hızı, jitter ve paket kaybı analizi
|   |-- statistics.py                       # Tanımlayıcı ve beyaz gürültü yoğunluğu istatistikleri
|   |-- spectral_analysis.py                # Welch PSD, rezonans tepeleri ve durağan segment tespiti
|   |-- allan_variance.py                   # Overlapping Allan Deviation ve Kalibr gürültü dışa aktarımı
|   |-- filtering.py                        # MA, Butterworth, Notch, Medyan ve Grup Gecikmesi analizi
|   |-- estimation.py                       # Strapdown Dead-Reckoning, Complementary & Attitude ESKF
|   |-- preintegration.py                   # Forster SO(3) On-Manifold IMU Pre-integration
|   |-- telemetry_grid.py                   # Multi-Packet Field Grid & Packet Grid Logger
|   |-- pj_bridge_streamer.py               # Canlı UDP/JSON yayıncısı ve LiveUDPPacketReceiver
|   |-- comparator.py                       # Çoklu veri seti karşılaştırma modülü
|   |-- report_generator.py                 # Tek dosyada taşınabilir HTML5 mühendislik raporu üreteci
|   |-- visualization.py                    # Matplotlib zaman serisi, PSD, ADEV, ESKF ve GT grafikleri
|   |-- generate_report_visuals.py          # Yüksek DPI Türkçe teknik diyagramlar ve rapor görselleri
|-- scripts/pj_transforms/                  # PlotJuggler 4 '# pj-script: python' dönüşüm betikleri
|-- extensions/plotjuggler_telemetry_grid/  # Çapraz platform Qt6/C++ PlotJuggler Toolbox eklenti kaynağı
|-- tests/                                  # 31 adet otomatik Pytest birim ve API testi
|-- plots/                                  # Üretilen tanılama grafikleri
|-- reports/                                # Üretilen bağımsız HTML raporları
|-- docs/                                   # KALMAN_FILTERS.md, MSCKF_RESEARCH.md, PLOTJUGGLER_RESEARCH.md, DEVELOPMENT_LOG.md
|-- pyproject.toml
|-- requirements.txt
|-- .gitignore
|-- README.md
```

---

## 3. Teknolojiler ve Bağımlılıklar

- **Platformlar:** Linux (Ubuntu) & Windows 11 (`Python >= 3.11`)
- **Temel Bağımlılıklar (`requirements.txt`):** `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`
- **Harici Görselleştirme:** PlotJuggler (`>= 3.x` / `4.0.0`)

---

## 4. Kurulum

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

## 5. Kullanım

### İnteraktif Localhost Web Panelini Başlatma
```bash
python -m src.web_app --port 8080
# veya ana CLI üzerinden:
python -m src.main --serve --port 8080
```
Tarayıcınızdan **`http://127.0.0.1:8080`** adresini açın.

### Tam CLI Analiz Hattını Çalıştırma
```bash
# Varsayılan sentetik 200 Hz IMU akışı
python -m src.main

# Gerçek EuRoC MAV / TUM-VI CSV dosyasını özel filtre parametreleriyle analiz etme
python -m src.main --input data/raw/euroc_V1_01_easy_imu0.csv --ma-window 15 --bw-cutoff 8.0 --bw-order 4 --prefix euroc

# Birden fazla IMU veri setini yan yana karşılaştırma
python -m src.main --compare data/samples/synthetic_imu.csv data/raw/euroc_V1_01_easy_imu0.csv

# PlotJuggler 4'e canlı UDP JSON paketleri akıtma (port 9870)
python -m src.main --input data/samples/synthetic_imu.csv --stream-udp --udp-port 9870
```

---

## 6. Veri Seti Formatları

### 6.1 Standart VIO IMU CSV Formatı (`dataset_format="standard"`)
| Sütun | Birim | Açıklama |
| :--- | :--- | :--- |
| `timestamp` | $\text{s}$ | Monoton olarak artan saniye cinsinden zaman damgası |
| `ax`, `ay`, `az` | $\text{m/s}^2$ | Gövde çerçevesinde 3 eksenli doğrusal ivme (özgül kuvvet) |
| `gx`, `gy`, `gz` | $\text{rad/s}$ | Gövde çerçevesinde 3 eksenli açısal hız |

### 6.2 EuRoC MAV & TUM-VI CSV Formatları (`dataset_format="euroc"` veya `"auto"`)
[ETH Zurich ASL EuRoC MAV Veri Seti](https://projects.asl.ethz.ch/datasets/euroc-mav/) içindeki `mav0/imu0/data.csv` dosyasıyla uyumludur:
```text
#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]
```
> **Sentetik Veri Notu:** `data/samples/` altındaki dosyalar (`synthetic_imu.csv`, `synthetic_euroc_imu.csv`, `plotjuggler_imu_comparison.csv`) geliştirme ve test amacıyla üretilmiş **deterministik sentetik simülasyonlardır**; gerçek fiziksel sensör kayıtları olarak sunulmamalıdır.

---

## 7. Staj 2 (Faz 2) Modülleri ve Kullanım

- **Görsel Ön-Uç ve Kalibrasyon (`src/visual_frontend.py`, `src/camera_calibration.py`):** EuRoC `cam0` / CLAHE, grid-bucketed FAST/ORB, KLT optik akış, RANSAC aykırı değer reddi ve Kalibr YAML (`T_cam_imu`, `timeshift_cam_imu`) hizalama.
- **Prototip MSCKF (`src/msckf.py`):** 15-durumlu IMU yayılımı, stokastik poz klonlama, kayan pencere marjinalizasyonu, Gauss-Newton 3B üçgenleme, QR sol sıfır uzayı izdüşümü ve $\chi^2$ kapılamalı Joseph-form güncelleme.
- **Ground-Truth Değerlendirme & Sağlık CLI (`src/trajectory_evaluation.py`, `src/sensor_health_cli.py`):** $SE(3)$ Umeyama hizalama, ATE/RPE/yönelim RMSE, NEES/$\pm 3\sigma$ tutarlılık ve ön-test sensör sağlık kontrolü:
  ```bash
  python -m src.sensor_health_cli --imu data/samples/synthetic_imu.csv --expected-hz 200
  ```
- **Docker ile Çalıştırma (`Dockerfile`, `docker-compose.yml`):**
  ```bash
  docker compose up --build
  ```

---

## 8. Testler

```bash
python -m pytest -v
```
- `tests/` altındaki otomatik `pytest` paketi; İME fazlarına ek olarak Faz 1 UDP stres testi, Faz 2 görsel ön-uç, Faz 3 prototip MSCKF, Faz 4 GT/NEES & sensör sağlık CLI ve Faz 5 Web VIO uç noktasını doğrular.

---

## 9. Sınırlamalar

1. **Sensör Analizi ve Tanılama Kapsamı (Tam Bir VIO Tahminleyicisi Değildir):** Bu araç IMU sinyallerini doğrular, karakterize eder, filtreler ve yönelim/ön-entegrasyon tanılamaları sunar; görsel öznitelik takibi veya tam 6-DoF MSCKF SLAM gerçekleştirmez.
2. **VIO Sistemlerinde Dijital Filtreleme Ödünleşimleri:** Sıfır-fazlı Butterworth filtreleme (`sosfiltfilt`) nedensel değildir (yalnızca çevrimdışı analiz içindir); nedensel IIR/FIR filtreleme ise gerçek zamanlı kamera-IMU birleştirmede dikkate alınması gereken bir geçirme bandı grup gecikmesine yol açar.
3. **Allan Deviation Kayıt Uzunluğu:** Uzun vadeli Rate Random Walk ($K$) parametresinin hassas çıkarımı çok saatlik durağan IMU kayıtları gerektirir; kısa uçuş kayıtları beyaz gürültü ($N$) ve kısa vadeli bias kararsızlığını ($B$) güvenilir şekilde yakalar.
