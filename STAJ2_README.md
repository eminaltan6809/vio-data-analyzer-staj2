# VIO Data Analyzer — Staj 2 Yol Haritası (Faz 2)

Bu belge, **RT ARTS** bünyesinde tamamlanan İME projesinin (`vio-data-analyzer-ime`) devamı niteliğindeki **30 iş günlük Staj 2** geliştirme planını ve teknik hedeflerini içerir.

> [!NOTE]
> İME teslimi için hazırlanan `vio-data-analyzer-ime` deposu referans sürüm olarak dondurulmuştur. Staj 2 kapsamındaki tüm yeni geliştirmeler bu depo (`vio-data-analyzer-staj2`) üzerinden yürütülmektedir.

---

## Mevcut Temel (İME Devir Durumu)

- **Veri & Analiz:** CSV / EuRoC IMU yükleyici, istatistikler, FFT/PSD spektral analiz, Allan Varyansı, Moving Average & Butterworth filtreleme (`src/`).
- **Durum Kestirimi Altyapısı:** 20 Hz On-Manifold IMU Pre-integration (`src/preintegration.py`) ve Attitude ESKF prototipi (`src/estimation.py`).
- **PlotJuggler & Web Paneli:** UDP `:9870` JSON akışı (`src/pj_bridge_streamer.py`), C++17 / Qt6 ABI v5 eklenti taslağı (`extensions/plotjuggler_telemetry_grid/`) ve `127.0.0.1:8080` Web Paneli (`src/web_app.py`).
- **Doğrulama:** 31 birim/entegrasyon testi (`pytest`) ve Linux/Windows GitHub Actions CI (`.github/workflows/ci.yml`).

---

## 30 İş Günlük Geliştirme Planı

### Faz 1 (1.–6. Gün): Native PlotJuggler Eklentisi ve Canlı Telemetri Akışı
- [x] **1. Gün:** Ubuntu Linux üzerinde Qt6 (`qt6-base-dev`), CMake ve PlotJuggler Plugin SDK (`ABI v5`) kurulumunun yapılması; `extensions/plotjuggler_telemetry_grid/` C++17 kaynağının incelenmesi ve `build_linux.sh` hazırlığı.
- [ ] **2. Gün:** Eklentinin Ubuntu üzerinde `.so` paylaşımlı kütüphane olarak derlenmesi, PlotJuggler içine yüklenerek temel grid yapısının doğrulanması. *(Ubuntu/Qt6 ortamı gerektirir; kaynak ve `build_linux.sh` hazır)*
- [x] **3. Gün:** Aynı C++17 eklenti kaynağının Windows ortamında Qt6 + MSVC/CMake (`build_windows.ps1`) ile `.dll` olarak derlenmesi. *(Derleme betiği `build_windows.ps1` hazır; MSVC/Qt6 kurulu makinede derlenebilir)*
- [x] **4. Gün:** `src/pj_bridge_streamer.py` üzerinden UDP `:9870` portuna JSON telemetri gönderimi ile `TelemetryGrid` ve `GridLogger` bileşenlerinin canlı test edilmesi.
- [x] **5. Gün:** 200 Hz+ canlı IMU akışında bellek kullanımı, paket kaybı ve arayüz yenileme gecikmesi için stres testleri ve tampon optimizasyonu.
- [x] **6. Gün:** Native eklentinin paketlenmesi, derleme dokümantasyonunun güncellenmesi ve Faz 1 entegrasyon testleri.

### Faz 2 (7.–12. Gün): Kamera Ön-Ucu ve Görsel Öznitelik Takibi
- [x] **7. Gün:** EuRoC MAV `V1_01_easy` kamera (`cam0`) görüntü akışı ve zaman damgası (`timestamp` ns) yapısının incelenmesi; OpenCV okuma ve ön işleme hattının kurulması.
- [x] **8. Gün:** Kamera karelerinde köşe/öznitelik tespiti için FAST ve ORB dedektörlerinin uygulanması, kare başına maksimum özellik sayısı ve grid bucketing ayarları.
- [x] **9. Gün:** Ardışık kamera kareleri arasında Lucas-Kanade (KLT) optik akış ile öznitelik takibi (`feature tracking`) modülünün geliştirilmesi ve iz ömrü istatistikleri.
- [x] **10. Gün:** RANSAC tabanlı Fundamental/Essential Matrix aykırı değer reddi (`outlier rejection`) adımının eklenmesi.
- [x] **11. Gün:** Kalibr formatındaki kamera iç/dış kalibrasyon parametrelerinin (`intrinsics`, `distortion`, `T_cam_imu`) okunması ve kamera-IMU zaman kayması (`time-offset`) hizalama kontrolü.
- [x] **12. Gün:** Görsel takip ön-ucunun birim testlerinin yazılması ve örnek kareler üzerinde takip çıktılarının görselleştirilmesi.

### Faz 3 (13.–20. Gün): Prototip MSCKF Güncelleme Katmanı
- [x] **13. Gün:** `src/preintegration.py` ve `src/estimation.py` modüllerinin durum vektörü ve kovaryans yapısının MSCKF genişlemesi için analiz edilmesi.
- [x] **14. Gün:** Yeni kamera karesi geldiğinde IMU durum vektörüne ve kovaryans matrisine kamera pozunun eklenmesi (`stochastic cloning` / poz klonlama).
- [x] **15. Gün:** Kayan pencere (`sliding window`) içindeki klonlanmış kamera pozlarının yönetimi ve marjinalizasyon kurallarının uygulanması.
- [x] **16. Gün:** Birden fazla kamera karesinde takip edilen öznitelikler için lineer ve doğrusal olmayan (Gauss-Newton) 3B nokta üçgenleme (`triangulation`) fonksiyonu.
- [x] **17. Gün:** Üçgenlenen 3B noktaların yeniden projeksiyon hatası (`reprojection error`) ve poz/nokta Jakobiyen matrislerinin ($H_X$, $H_f$) kodlanması.
- [x] **18. Gün:** Özellik konumuna bağlı belirsizliği durum güncellemesinden ayırmak için QR ayrıştırması / sol sıfır uzayı izdüşümü (`left nullspace projection`) adımı.
- [x] **19. Gün:** Ki-kare ($\chi^2$) / Mahalanobis uzaklığı kapılamalı (`gating`) Kalman ölçüm güncellemesinin eklenmesi.
- [x] **20. Gün:** Prototip MSCKF güncelleme hattının uçtan uca çalıştırılması, sayısal kararlılık ve kovaryans pozitif-belirlilik kontrolleri.

### Faz 4 (21.–25. Gün): Ground-Truth Doğrulama ve Otomasyon
- [x] **21. Gün:** EuRoC Ground-Truth yörünge verisinin (`state_groundtruth_estimate0/data.csv`) zaman damgası eşleştirme ve $SE(3)$ hizalama modülünün yazılması.
- [x] **22. Gün:** Prototip MSCKF çıktılarının Ground-Truth'a göre 3B konum RMSE (ATE/RPE) ve yönelim hata metriklerinin hesaplanması ve grafiklere dökülmesi.
- [x] **23. Gün:** Filtre tutarlılığını ölçmek için NEES (`Normalized Estimation Error Squared`) ve $\pm 3\sigma$ kovaryans zarfı doğrulama testleri.
- [x] **24. Gün:** Test öncesi otomatik sensör sağlık kontrolü (örnekleme hızı kararlılığı, eksik paket, IMU gürültü tabanı, kamera-IMU senkron kontrolü) CLI aracının geliştirilmesi.
- [x] **25. Gün:** Projenin Linux ortamında tek komutla tekrarlanabilir çalıştırılması için `Dockerfile` ve Docker Compose şablonunun hazırlanması.

### Faz 5 (26.–30. Gün): Web Arayüzü, CI/CD ve Kapanış
- [x] **26. Gün:** Localhost Web Paneli'ne (`src/web_app.py`, `127.0.0.1:8080`) 3B yörünge karşılaştırma ve öznitelik takip özet görünümünün eklenmesi.
- [x] **27. Gün:** Görsel ön-uç, üçgenleme, poz klonlama ve RMSE/NEES modülleri için kapsamlı `pytest` testlerinin yazılması.
- [x] **28. Gün:** `.github/workflows/ci.yml` hattının yeni modülleri ve OpenCV bağımlılıklarını kapsayacak şekilde güncellenip doğrulanması.
- [x] **29. Gün:** `README.md` ve `docs/` altındaki teknik dokümantasyonun güncellenmesi.
- [x] **30. Gün:** Tüm testlerin (`pytest`) çalıştırılması, kod temizliği ve Staj 2 kapanışı.
