# PlotJuggler 4 C++ Toolbox Eklentisi: VIO Telemetri Izgarası ve Grid Logger

Bu klasör, **Multi-Packet Field Grid** ve **Packet Grid Logger** özelliklerini doğrudan PlotJuggler 4 içine yerel bir `Toolbox` eklentisi (`manifest.json` ABI v5) olarak yerleştiren çapraz platform (Ubuntu Linux `.so` ve Windows `.dll`) Qt6 / CMake kaynak paketini içerir.

> **Derleme Durumu Notu:** MSVC 2022, CMake ve Qt 6 C++ SDK kurulu olmadığı için bu Windows makinede derlenmemiştir. **Ubuntu Linux** üzerinde, PlotJuggler 4 Plugin SDK başlık dosyaları mevcut olduğunda şu komutlarla derlenebilir:
> ```bash
> sudo apt install build-essential cmake qt6-base-dev
> cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPLOTJUGGLER_SDK_DIR=/path/to/plotjuggler-sdk
> cmake --build build --parallel
> ```
> Ardından `toolbox_telemetry_grid_plugin.so` ve `manifest.json` dosyalarını `~/.local/share/PlotJuggler/plugins/toolbox-telemetry-grid/` dizinine kopyalayıp `pj-plugin-check` ile doğrulayabilirsiniz.
