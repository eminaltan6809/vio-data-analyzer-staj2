# PlotJuggler 4 C++ Toolbox Eklentisi: VIO Telemetri Izgarası ve Grid Logger

Bu klasör, **Multi-Packet Field Grid** ve **Packet Grid Logger** özelliklerini doğrudan PlotJuggler 4 içine yerel bir `Toolbox` eklentisi (`manifest.json` ABI v5) olarak yerleştiren çapraz platform (Ubuntu Linux `.so` ve Windows `.dll`) Qt6 / CMake kaynak paketini içerir.

## Performans ve Tampon Optimizasyonu (Faz 1)
- **Sınırlı Halka Tampon (Bounded Ring-Buffer):** `max_logger_rows_` (varsayılan `5000`) ile 200 Hz+ akışlarda bellek büyümesi sınırlandırılmıştır.
- **20 Hz Arayüz Yenileme Tavanı:** `ui_refresh_interval_ms_` (`50 ms`) ile arayüz güncellemeleri birleştirilerek (`flushUiUpdates`) yüksek frekanslı UDP paketlerinde UI gecikmesi önlenir.
- **CSV Dışa Aktarma:** `exportLoggerCsv` ile tamponlanan satırlar doğrudan CSV dosyasına aktarılır.

## Ubuntu Linux Derleme (`.so`)
```bash
sudo apt install build-essential cmake qt6-base-dev
./build_linux.sh /path/to/plotjuggler-sdk
```

## Windows Derleme (`.dll`)
```powershell
.\build_windows.ps1 -SdkDir "C:\PlotJuggler\sdk" -QtPrefix "C:\Qt\6.6.3\msvc2019_64"
```
Eklenti dosyaları otomatik olarak `%LOCALAPPDATA%\PlotJuggler\plugins\toolbox-telemetry-grid\` dizinine kopyalanır.
