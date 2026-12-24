# Geliştirme Günlüğü — VIO Data Analyzer

Bu belge, tüm proje fazları boyunca gerçekleştirilen mühendislik ilerlemesini, mimari kararları, karşılaşılan sorunları ve doğrulama sonuçlarını kronolojik olarak kaydeder.

---

## Faz 1: Ortam ve Proje Yapısı
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

### 1. Çalışma Alanı ve Ortam İncelemesi
- `c:\Users\emin\Desktop\viodataanalyzer` dizini incelendi.
- İşletim sistemi doğrulandı: Microsoft Windows NT `10.0.26300.0` (Windows 11).
- Python `3.11.9` kurulumu ve `.venv` sanal ortamı oluşturuldu.
- **Karşılaşılan Sorunlar ve Çözümler:**
  - `py -3.11` başlatıcı keşif sorunu doğrulandı (yeniden başlatma gerekmeden `HKCU\Software\Python` üzerinden çözüldü).
  - PowerShell `.venv\Scripts\Activate.ps1` yürütme ilkesi `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force` ile kalıcı olarak çözüldü.
  - `src/__init__.py` içinde Matplotlib önbellek dizini için `_ensure_writable_mpl_config()` eklendi.
  - Git `2.56.0.windows.4` doğrulandı, `git init` ve `.gitignore` oluşturuldu.

### 2. Proje Mimarisi ve İskelet Oluşturma
- Modüler klasör yapısı (`data/raw`, `data/processed`, `data/samples`, `src`, `tests`, `plots`, `docs`) ve `requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`) oluşturuldu.
- `src/main.py` ortam doğrulaması ve ilk test çalıştırıldı (`1 passed`).

---

## Faz 2: Veri Altyapısı
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

### 1. CSV Şeması ve EuRoC MAV Format Uyumluluğu
- Standart 7 sütunlu IMU şeması (`timestamp, ax, ay, az, gx, gy, gz`) ve ASL ETH Zurich **EuRoC MAV** formatı için otomatik algılama (`dataset_format="auto"`) geliştirildi.
- **Mimari Karar (EuRoC 64-bit Nanosaniye Zaman Damgaları):** 19 haneli epoch nanosaniye değerlerinin `float64`'e doğrudan çevrilmesinde oluşan IEEE-754 53-bit anlamlı basamak yuvarlama hatasını önlemek için başlangıç zaman damgası 64-bit tam sayı aritmetiğinde çıkarılarak (`(ts_ns - ts_ns[0]) * 1e-9`) saniyeye dönüştürüldü.

### 2. Sentetik Örnek Veri Üretimi ve Doğrulama
- Deterministik sentetik veri üreticisi (`seed=42`, $200\text{ Hz}$, $10.0\text{ s}$, $2001$ örnek) yazılarak `data/samples/synthetic_imu.csv` ve `data/samples/synthetic_euroc_imu.csv` üretildi.
- `tests/test_data_loader.py` içinde 9 birim testi eklendi ve geçti (`9 passed`).

---

## Faz 3: IMU Analizi, İstatistikler ve Görselleştirme
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

- `src/statistics.py`: 6 eksen + 3B normlar (`accel_norm`, `gyro_norm`) için tanımlayıcı istatistikler, ilk-fark beyaz gürültü standart sapması ($\hat{\sigma}_{\text{noise}} = \text{std}(\Delta x)/\sqrt{2}$) ve spektral gürültü yoğunluğu ($\hat{\sigma}_{\text{noise}}/\sqrt{f_s}$) eklendi.
- `src/imu_analysis.py`: Örnekleme aralığı ($\Delta t$) analizi, saat jitter'ı ve kayıp ölçüm boşluğu (gap) tespiti eklendi.
- `src/visualization.py`: İvmeölçer, jiroskop, örnekleme aralığı ve istatistiksel dağılım grafikleri eklendi.
- `tests/test_statistics.py` ile toplam **15 test** geçti.

---

## Faz 4: Sinyal Filtreleme
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

- `src/filtering.py`: `moving_average_filter()` (`centered` / `causal`) ve `butterworth_lowpass_filter()` (`sosfiltfilt` sıfır-fazlı / `sosfilt` nedensel) Nyquist kesim frekansı doğrulamasıyla uygulandı.
- `compare_raw_and_filtered()` ile gürültü azaltma yüzdesi, artık RMS ve korelasyon metrikleri hesaplandı; filtre sınırlamaları (yan lob sızıntısı, nedensel grup gecikmesi) belgelendi.
- `tests/test_filtering.py` ile toplam **20 test** geçti.

---

## Faz 5: PlotJuggler Araştırması ve Entegrasyonu
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

- `docs/PLOTJUGGLER_RESEARCH.md` hazırlandı; `data/samples/plotjuggler_imu_comparison.csv` ve `data/samples/plotjuggler_vio_layout.xml` üretildi.
- Yerel makinede kurulu **PlotJuggler 4.0.0** (`C:\Program Files\PlotJuggler4\bin\PlotJuggler4.exe`) incelendi ve `pj-plugin-check.exe` ile 16 ABI v5 eklentisi doğrulandı (`"outcome": "admitted"`).

---

## Faz 6: Kalman Filtreleri ve MSCKF Araştırması
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

- `docs/KALMAN_FILTERS.md` (KF, EKF, 15-durumlu ESKF, $SO(3)$ kinematiği ve $\mathbf{Q}_c$ bağlantısı) ve `docs/MSCKF_RESEARCH.md` (stokastik kamera klonlama, perspektif artıklar, QR sol-boş-uzay izdüşümü $\mathbf{A}_j^\top \mathbf{H}_{f,j} = \mathbf{0}$, karmaşıklık ve sınırlamalar) dokümanları yazıldı.

---

## Faz 7: İlk Doğrulama ve Gerçek EuRoC Uçuş Verisi Testi
**Tarih:** 2026-11-02  
**Durum:** Tamamlandı

- Gerçek ETH Zurich EuRoC MAV `V1_01_easy` ADIS16448 200 Hz IMU kaydı (`data/raw/euroc_V1_01_easy_imu0.csv`, `29.120` örnek, `145.60 s`) indirildi ve analiz edildi:
  - Medyan örnekleme hızı `200.003 Hz` ($\Delta t = 4.9999\text{ ms}$, saat jitter'ı $0.11\ \mu\text{s}$, 0 kayıp paket).
  - Ortalama 3B ivme normu $\|\mathbf{a}\|_2 = 9.8012\ \text{m/s}^2$.
  - 4. derece $6\text{ Hz}$ Butterworth LPF, ivmeölçerdeki yüksek frekanslı rotor titreşim gürültüsünü **%98.99–%99.43**, jiroskop gürültüsünü **%85.55–%94.34** oranında azalttı.

---

## Faz 8: İleri Seviye IMU Analitiği, Kestirim Prototipleri, Multi-Packet Telemetri Grid ve PlotJuggler Eklentisi
**Tarih:** 2026-12-23  
**Durum:** Tamamlandı

1. **Spektral PSD, Statik Hizalama ve Overlapping Allan Variance:**
   - `src/spectral_analysis.py` (`compute_axis_psd`, `recommend_butterworth_cutoff`, `detect_static_segments`) ve `src/allan_variance.py` (`compute_allan_deviation`, `export_kalibr_noise_params`) uygulandı.
2. **Genişletilmiş Filtreleme ve Grup Gecikmesi (`src/filtering.py`):**
   - 2. derece IIR Notch filtresi, 1D Medyan filtresi, teorik passband grup gecikmesi (`83.04 ms` @ `fc=6 Hz, N=4`) ve empirik `estimate_causal_lag_ms()` eklendi.
3. **Kinematik Dead-Reckoning ve Attitude ESKF (`src/estimation.py`):**
   - 6-DoF Strapdown Dead-Reckoning (`145.6 s` EuRoC uçuşunda kamerasız `2448.14 m` sürüklenme), Complementary Filter ve 6-durumlu Attitude ESKF uygulandı.
4. **Multi-Packet Field Grid ve Packet Grid Logger (`src/telemetry_grid.py`):**
   - $N$ satırlı genişletilebilir `MultiPacketFieldGrid` (farklı paketlerdeki en güncel alanları izleme) ve tek paketten çoklu alanları satır satır loglayan `PacketGridLogger` (CSV/JSONL dışa aktarım) geliştirildi.
5. **PlotJuggler Canlı Akış ve C++ Eklenti Paketi:**
   - `src/pj_bridge_streamer.py` (UDP/JSON yayıncı), `scripts/pj_transforms/` (`# pj-script: python` betikleri) ve `extensions/plotjuggler_telemetry_grid/` (Qt6/CMake ABI v5 Toolbox eklenti paketi) oluşturuldu.
6. **Çoklu Format, HTML Rapor ve Linux CI:**
   - TUM-VI ve JSONL desteği (`src/data_loader.py`), tek dosyalı HTML5 rapor (`src/report_generator.py`), `pyproject.toml` ve `.github/workflows/ci.yml` eklendi (`26 passed`).

---

## Faz 9: Localhost Web Paneli, On-Manifold Pre-integration, EuRoC Ground-Truth Doğrulaması ve GitHub Yayını
**Tarih:** 2026-12-23 / 2026-12-24  
**Durum:** Tamamlandı

1. **Gerçek EuRoC `V1_01_easy` Ground-Truth Doğrulaması (`src/estimation.py`, `src/visualization.py`):**
   - `data/raw/euroc_V1_01_easy_gt.csv` (`28.712` örnek) ile nanosaniye hizalamalı 3B eğim hatası ölçüldü:
     - **6-Durumlu Attitude ESKF:** `tilt_rmse_deg = 4.084°`, `pitch_rmse_deg = 2.059°`.
     - **Euler Complementary Filter:** `tilt_rmse_deg = 39.159°`.
2. **On-Manifold IMU Pre-integration (`src/preintegration.py`):**
   - 20 Hz kamera aralıkları için $\Delta\mathbf{R}, \Delta\mathbf{v}, \Delta\mathbf{p}$ ve $9\times 9$ kovaryans yayılımı eklendi.
3. **Çoklu Veri Seti Karşılaştırma ve Canlı UDP Alıcı (`src/comparator.py`, `src/pj_bridge_streamer.py`):**
   - `--compare` CLI komutu, `LiveUDPPacketReceiver` arka plan dinleyicisi ve Ubuntu için `build_linux.sh` eklendi.
4. **Sade ve İnteraktif Localhost Web Paneli (`src/web_app.py`):**
   - Harici bağımlılıksız `ThreadingHTTPServer` web uygulaması (`http://127.0.0.1:8080`, `--serve` bayrağı, CSV içe aktarma, canlı SVG önizleme, 5 sekmeli arayüz) oluşturuldu.
5. **Doğrulama ve GitHub Actions CI:**
   - `tests/test_phase9_features.py` ile toplam **31 / 31 test** geçti.
   - Proje `eminaltan6809/vio-data-analyzer-ime` public GitHub reposuna yüklendi ve **GitHub Actions CI** (`ubuntu-latest` ve `windows-latest`, Python `3.11` & `3.12`) tüm işlerden başarıyla geçti.
   - Tüm proje dokümantasyonları Türkçeye çevrildi.
