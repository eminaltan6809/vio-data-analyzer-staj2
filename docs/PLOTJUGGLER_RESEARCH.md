# PlotJuggler Mimarisi, Derleme Süreci ve Entegrasyon Araştırması

**Depo:** https://github.com/facontidavide/PlotJuggler  
**Yazar:** Davide Faconti  
**Lisans:** MPL-2.0 (Mozilla Public License 2.0)

---

## 1. Amaç ve Yazılım Mimarisi

**PlotJuggler**, özellikle robotik, havacılık ve otonom araç telemetrisi (ROS 1 / ROS 2 bag dosyaları, PX4 ULog, CSV, MCAP, Parquet, ZeroMQ, MQTT, WebSockets) gibi zaman serisi verilerini görselleştirmek, incelemek ve dönüştürmek için tasarlanmış yüksek performanslı, Qt tabanlı bir C++ uygulamasıdır.

### 1.1 Üst Düzey Modüler Mimari

```mermaid
flowchart TD
    subgraph Sources["Giriş Kaynakları ve Akışlar"]
        CSV["CSV / Parquet / MCAP / ULog Dosyaları"]
        Stream["Canlı Akışlar (UDP / ZMQ / WebSocket / ROS)"]
    end

    subgraph Plugins["Qt Eklenti Katmanı (plotjuggler_base)"]
        DL["DataLoader Eklentileri\n(Dosya İçe Aktarıcılar)"]
        DS["DataStreamer Eklentileri\n(Gerçek Zamanlı Akışlar)"]
        PF["ParserFactory Eklentileri\n(Mesaj Çözücüler)"]
        TB["Toolbox Eklentileri\n(Sinyal İşleme / FFT / Grid)"]
        SP["StatePublisher Eklentileri\n(Zaman İmleci Oynatıcı)"]
    end

    subgraph Core["Çekirdek Veri Deposu ve Reaktif Motor"]
        PDM["PlotDataMapRef\n(Sayısal, Metin ve Özel Seriler)"]
        Lua["Reaktif Dönüşümler ve Özel Seriler\n(Lua / Python / C++ Transform)"]
    end

    subgraph UI["Görselleştirme Katmanı (plotjuggler_app)"]
        Qwt["Özel Qwt Grafik Bileşenleri\n(Yakınlaştırma, Kaydırma, XY Yörünge)"]
        Layout["XML Yerleşim Yöneticisi"]
    end

    CSV --> DL
    Stream --> DS
    DS --> PF
    DL --> PDM
    PF --> PDM
    PDM <--> TB
    PDM <--> Lua
    PDM --> Qwt
    PDM --> SP
    Layout <--> Qwt
```

### 1.2 Çekirdek Veri Yapıları (`plotjuggler_base`)
Tüm dahili veri yapıları `include/PlotJuggler/` altında tanımlanır:
- **`PlotData` (`TimeSeries<double>`)**: Monoton olarak sıralanmış `(double timestamp, double value)` çiftlerini saklar. Zaman imleci senkronizasyonu için hızlı ikili arama (`getIndexFromX`) ile milyonlarca veri noktası için optimize edilmiştir.
- **`PlotDataMapRef`**: Seri adlarını (ör. `"ax"`, `"bw_ax"`, `"/imu0/angular_velocity/x"`) kendi `PlotData` zaman serisi kapsayıcılarına eşleyen merkezi sözlüktür. Her eklentiye referans olarak geçirilir.
- **Dönüşüm Fonksiyonları (`TransformFunction` / `SingleTransformFunction`)**: Noktadan noktaya veya pencereli zaman serisi dönüşümleri sağlar (Moving Average, Türev, İntegral, Alçak Geçiren Filtre, Lua ve Python `# pj-script: python` betikleri).

---

## 2. Windows ve Linux Derleme Gereksinimleri ve Ortam İncelemesi

### 2.1 Kaynaktan Derleme İçin Gerekli Bağımlılıklar
PlotJuggler **C++17**, **CMake** ve **Qt** (PlotJuggler 3.x için Qt 5.15, PlotJuggler 4.0.0 için **Qt 6**) kullanır:
1. **C++17 Derleyici**: Ubuntu Linux'ta `g++` (`build-essential`), Windows'ta Visual Studio 2022 (MSVC v143).
2. **CMake**: Sürüm `>= 3.16`.
3. **Qt SDK**: Ubuntu'da `qt6-base-dev` (veya Qt 5.15), Windows'ta Qt SDK.

### 2.2 Kurulmuş PlotJuggler 4.0.0 İncelemesi ve Ortam Değerlendirmesi
- **Doğrulanan Yerel Kurulum (`C:\Program Files\PlotJuggler4`)**:
  - **Uygulama İkili Dosyası**: `C:\Program Files\PlotJuggler4\bin\PlotJuggler4.exe` (PlotJuggler `4.0.0`, **Qt 6** tabanlı — `Qt6Core.dll`, `Qt6Gui.dll`, `Qt6Widgets.dll`, `Qt6OpenGLWidgets.dll` ve gömülü `python312.dll` içerir).
  - **Eklenti Doğrulama Aracı**: `C:\Program Files\PlotJuggler4\bin\pj-plugin-check.exe`.
  - **Kurulu Resmi Eklentiler (`C:\Program Files\PlotJuggler4\lib\plotjuggler\plugins`, ABI v5)**:
    - `pj-plugin-check.exe` çıktısıyla `"outcome": "admitted"` olarak doğrulanan 16 eklenti: `csv-loader` (`v1.0.6`), `parquet-loader` (`v1.0.2`), `mcap-loader` (`v1.2.0`), `ulog-loader`, `toolbox-transform-editor` (`v1.0.4`), `toolbox-quaternion`, `toolbox-mosaico`.
- **Derleme Değerlendirmesi**:
  - Bu Windows makinede MSVC 2022, CMake ve Qt 6 C++ SDK kurulu olmadığından yerel C++ `.dll` derlemesi bu makinede yapılmamıştır.
  - Bunun yerine anında çalışan `# pj-script: python` dönüşüm betikleri (`scripts/pj_transforms/`) ve canlı UDP JSON yayıncısı (`src/pj_bridge_streamer.py`) hazırlanmış; ayrıca Ubuntu Linux (`.so`) ve Windows (`.dll`) için tam C++17/Qt6 `Toolbox` eklenti paketi (`extensions/plotjuggler_telemetry_grid/`) oluşturulmuştur.

---

## 3. Belgelenmiş Kaynak Derleme Süreci

### Ubuntu Linux Üzerinde Derleme
```bash
sudo apt update && sudo apt install -y build-essential cmake qt6-base-dev
cd extensions/plotjuggler_telemetry_grid
./build_linux.sh /path/to/plotjuggler-sdk
```

### Windows Üzerinde Conda-Forge ile PlotJuggler Derleme
```powershell
git clone https://github.com/facontidavide/PlotJuggler.git
cd PlotJuggler
conda create -n pj_build -c conda-forge vs2022_win-64 cmake ninja qt-main=5.15 zeromq cppzmq mosquitto protobuf zstd lz4 -y
conda activate pj_build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=./install
cmake --build build --config Release --target install
```

---

## 4. Desteklenen Giriş Formatları ve Hazırlanan VIO Örnek Verileri

### 4.1 PlotJuggler CSV Yükleyicisi (`DataLoadCSV`)
- Virgül (`,`), noktalı virgül (`;`), boşluk veya sekme ayraçlarını destekler.
- Herhangi bir sayısal sütunu (`timestamp` veya `#timestamp [ns]`) zaman ekseni olarak seçebilir.

### 4.2 VIO Data Analyzer Tarafından Hazırlanan Uyumlu Dosyalar
1. **`data/samples/synthetic_imu.csv`** (`timestamp,ax,ay,az,gx,gy,gz`)
2. **`data/samples/synthetic_euroc_imu.csv`** (`#timestamp [ns],w_RS_S_x...`)
3. **`data/samples/plotjuggler_imu_comparison.csv`** ve **`data/processed/euroc_plotjuggler_imu_comparison.csv`**: Ham, Moving Average, Butterworth LPF ve ESKF Roll/Pitch serilerini yan yana içerir.
4. **`data/samples/plotjuggler_vio_layout.xml`**: İki sekmeli hazır PlotJuggler yerleşim dosyası (`accel_norm_3d` özel matematik fonksiyonu dahil).

---

## 5. Eklenti ve Uzantı Geliştirme Mimarisi

PlotJuggler üç farklı genişletme mekanizması sunar:

### 5.1 Gömülü Python / Lua Betikleri (C++ Derleme Gerektirmez)
PlotJuggler 4, `pybind11` üzerinden gömülü `python312.dll` çalıştırır. `scripts/pj_transforms/` altındaki `# pj-script: python` dosyaları doğrudan PlotJuggler 4 Transform Editor'e yapıştırılarak `VIO Butterworth LPF`, `VIO Moving Average` ve `VIO 3D Vector Norm` dönüşümleri olarak çalıştırılabilir.

### 5.2 Yerel C++ Qt Eklenti Mimarisi (`extensions/plotjuggler_telemetry_grid/`)
`manifest.json` (ABI v5) ve Qt6 `QWidget` arayüzü ile `Multi-Packet Latest-Value Field Grid` ve `Packet Grid Logger` bileşenlerini PlotJuggler 4 içine bir `Toolbox` eklentisi olarak gömen kaynak paket `extensions/plotjuggler_telemetry_grid/` altında yer almaktadır.
