# PlotJuggler 4 C++ Toolbox Extension: VIO Telemetry Grid & Grid Logger

This folder contains the cross-platform (Ubuntu Linux `.so` & Windows `.dll`) Qt6 / CMake source package for docking the **Multi-Packet Field Grid** and **Packet Grid Logger** directly inside PlotJuggler 4 as a native `Toolbox` plugin (`manifest.json` ABI v5).

> **Build Status Note:** Not compiled on this Windows machine because MSVC 2022, CMake, and Qt 6 C++ SDK are not installed. On **Ubuntu Linux**, you can compile it once the PlotJuggler 4 Plugin SDK headers are present:
> ```bash
> sudo apt install build-essential cmake qt6-base-dev
> cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPLOTJUGGLER_SDK_DIR=/path/to/plotjuggler-sdk
> cmake --build build --parallel
> ```
> Then copy `toolbox_telemetry_grid_plugin.so` + `manifest.json` into `~/.local/share/PlotJuggler/plugins/toolbox-telemetry-grid/` and validate with `pj-plugin-check`.
