# PlotJuggler Architecture, Build Process, and Integration Research

**Repository:** https://github.com/facontidavide/PlotJuggler  
**Author:** Davide Faconti  
**License:** MPL-2.0 (Mozilla Public License 2.0)

---

## 1. Purpose and Software Architecture

**PlotJuggler** is a high-performance, Qt-based C++ application designed for visualizing, inspecting, and transforming time-series data—particularly robotics, aerospace, and autonomous vehicle telemetry (ROS 1 / ROS 2 bags, PX4 ULog, CSV, MCAP, Parquet, ZeroMQ, MQTT, WebSockets).

### 1.1 High-Level Modular Architecture

```mermaid
flowchart TD
    subgraph Sources["Input Sources & Streams"]
        CSV["CSV / Parquet / MCAP / ULog Files"]
        Stream["Live Streams (UDP / ZMQ / WebSocket / ROS)"]
    end

    subgraph Plugins["Qt Plugin Layer (plotjuggler_base)"]
        DL["DataLoader Plugins\n(File Importers)"]
        DS["DataStreamer Plugins\n(Real-Time Streams)"]
        PF["ParserFactory Plugins\n(Message Decoders)"]
        TB["Toolbox Plugins\n(Signal Processing / FFT / Quarantine)"]
        SP["StatePublisher Plugins\n(Time-Cursor Replay)"]
    end

    subgraph Core["Core Data Store & Reactive Engine"]
        PDM["PlotDataMapRef\n(Numeric, String, & UserDefined Series)"]
        Lua["Reactive Transforms & Custom Series\n(Lua / C++ TransformFunction)"]
    end

    subgraph UI["Visualization Layer (plotjuggler_app)"]
        Qwt["Custom Qwt Plot Widgets\n(Zoom, Pan, XY Orbit, Time Tracker)"]
        Layout["XML Layout Manager"]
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

### 1.2 Core Data Structures (`plotjuggler_base`)
All internal data structures are defined in `include/PlotJuggler/`:
- **`PlotData` (`TimeSeries<double>`)**: Stores monotonically ordered pairs of `(double timestamp, double value)`. Optimized for millions of data points with fast binary search (`getIndexFromX`) for time-cursor synchronization.
- **`PlotDataMapRef`**: Central dictionary mapping string series names (e.g., `"ax"`, `"bw_ax"`, `"/imu0/angular_velocity/x"`) to their `PlotData` time-series containers.Passed by reference to every plugin.
- **Transform Functions (`TransformFunction` / `SingleTransformFunction`)**: Point-to-point or windowed time-series transformations (e.g., Moving Average, Derivative, Integral, First-Order Low-Pass, Outlier Removal, and custom Lua scripts).

---

## 2. Windows Build Requirements & Environment Feasibility Assessment

### 2.1 Required Dependencies for Building from Source on Windows 11
PlotJuggler is written in **C++17** and uses **CMake** and **Qt 5** (specifically `Qt5Core`, `Qt5Widgets`, `Qt5Xml`, `Qt5Svg`, `Qt5OpenGL`, `Qt5PrintSupport`, `Qt5Network`, `Qt5WebSockets`, `Qt5Concurrent`).

To compile PlotJuggler natively on Windows 11, the following toolchain is required:
1. **C++17 Compiler**: Microsoft Visual Studio 2022 (MSVC v143 build tools) or MinGW-w64.
2. **CMake**: Version `>= 3.16`.
3. **Qt5 SDK**: Qt `5.15.x` (`msvc2019_64` build).
4. **Third-Party C++ Libraries** (bundled in `3rdparty/` or fetched via `vcpkg` / `conda`):
   - Bundled in repo: `Qwt`, `Lua 5.4`, `nlohmann_json`, `fmt`, `sol2`, `backward-cpp`, `color_widgets`.
   - External optional plugins: `ZeroMQ`, `Mosquitto (MQTT)`, `Protobuf`, `Arrow/Parquet`, `zstd`, `lz4`.

### 2.2 Installed PlotJuggler 4.0.0 Inspection & Environment Feasibility
- **Verified Local Installation (`C:\Program Files\PlotJuggler4`)**:
  - **Application Binary**: `C:\Program Files\PlotJuggler4\bin\PlotJuggler4.exe` (PlotJuggler `4.0.0`, built on **Qt 6** (`Qt6Core.dll`, `Qt6Gui.dll`, `Qt6Widgets.dll`, `Qt6OpenGLWidgets.dll`) with embedded `python312.dll`).
  - **Plugin Validator CLI**: `C:\Program Files\PlotJuggler4\bin\pj-plugin-check.exe`.
  - **Installed Official Plugins (`C:\Program Files\PlotJuggler4\lib\plotjuggler\plugins`, ABI v5)**:
    - Verified via `pj-plugin-check.exe`: `"outcome": "admitted"`, 16 plugins verified including:
      - `csv-loader` (`v1.0.6`, `csv_source_plugin.dll`)
      - `parquet-loader` (`v1.0.2`), `mcap-loader` (`v1.2.0`), `ulog-loader`
      - `toolbox-transform-editor` (`v1.0.4`, `toolbox_transform_editor_plugin.dll` — Lua derived time-series transform editor)
      - `toolbox-quaternion` (`toolbox_quaternion_plugin.dll` — quaternion to Euler/RPY conversion)
      - `toolbox-mosaico`
- **Source Build Assessment on Windows 11**:
  - While PlotJuggler 4.0.0 is already installed and ready to use on this machine, compiling the core application or C++ ABI v5 `.dll` plugins from source (`https://github.com/PlotJuggler/pj-official-plugins`) requires MSVC 2022 (`cl.exe`), CMake, and the Qt 6 C++ SDK, which are not currently installed in the system `PATH`.
  - Therefore, immediate visualization and custom Lua transformations use the installed `PlotJuggler4.exe` binary directly, while Section 3 documents the full C++ build workflow for future C++ DSO plugin compilation.

---

## 3. Documented Windows Source Build Process

When building PlotJuggler from source on Windows 11, the official upstream project uses a `conda` / `mamba` environment (see `.github/workflows` in the PlotJuggler repository) or `vcpkg` + MSVC:

### Option A: Official Conda-Forge Build Workflow (Recommended by Upstream)
```powershell
# 1. Clone PlotJuggler repository
git clone https://github.com/facontidavide/PlotJuggler.git
cd PlotJuggler

# 2. Create a conda environment with C++ compilers, CMake, Ninja, and Qt5
conda create -n pj_build -c conda-forge vs2022_win-64 cmake ninja qt-main=5.15 zeromq cppzmq mosquitto protobuf zstd lz4 -y
conda activate pj_build

# 3. Configure and build with CMake + Ninja
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=./install
cmake --build build --config Release --target install
```

### Option B: MSVC 2022 + Qt5 MaintenanceTool + CMake
```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/5.15.2/msvc2019_64/lib/cmake"
cmake --build build --config Release --parallel
```

---

## 4. Supported Input Formats & Prepared VIO Sample Data

### 4.1 PlotJuggler CSV Loader (`DataLoadCSV`)
PlotJuggler's built-in `DataLoadCSV` plugin supports:
- Comma-separated (`,`), semicolon-separated (`;`), space, or tab delimiters.
- Column headers on row 1.
- Selecting any numeric column as the **Time Axis** (e.g., `timestamp` or `#timestamp [ns]`), or using row index if no time column is chosen.

### 4.2 Compatible Sample Files Prepared by VIO Data Analyzer
Running `python -m src.main` generates three PlotJuggler-compatible CSV files and one ready-to-use PlotJuggler layout file:

1. **`data/samples/synthetic_imu.csv`**:
   - Columns: `timestamp,ax,ay,az,gx,gy,gz`
   - Time axis column to select in PlotJuggler: `timestamp`
2. **`data/samples/synthetic_euroc_imu.csv`**:
   - Columns: `#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]`
   - Time axis column to select in PlotJuggler: `#timestamp [ns]`
3. **`data/samples/plotjuggler_imu_comparison.csv`**:
   - Contains raw and filtered IMU signals side by side (`19` columns, `2001` rows at `200 Hz`):
     - `timestamp`
     - Raw axes: `ax, ay, az, gx, gy, gz`
     - Moving Average (`w=11`) axes: `ma_ax, ma_ay, ma_az, ma_gx, ma_gy, ma_gz`
     - Butterworth LPF (`fc=6 Hz, N=4`) axes: `bw_ax, bw_ay, bw_az, bw_gx, bw_gy, bw_gz`
4. **`data/samples/plotjuggler_vio_layout.xml`**:
   - Pre-configured PlotJuggler layout with two tabs (`Accelerometer (Raw vs Filtered)` and `Gyroscope (Raw vs Filtered)`) and a built-in Lua reactive custom series computing `accel_norm_3d = sqrt(ax^2 + ay^2 + az^2)`.

### 4.3 Importing & Visualizing in PlotJuggler
1. Launch PlotJuggler.
2. Under **Data** -> **File**, click **Load** and select `data/samples/plotjuggler_imu_comparison.csv`.
3. In the CSV Loader dialog, select **`timestamp`** as the time index column and click **OK**.
4. Under **Layout**, click **Load** and select `data/samples/plotjuggler_vio_layout.xml` (or drag `ax`, `ma_ax`, and `bw_ax` onto a plot canvas).

---

## 5. Plugin and Extension Development Architecture

PlotJuggler provides two distinct extension mechanisms:

### 5.1 Lightweight Reactive Lua Extensions (No C++ Compilation Required)
PlotJuggler embeds **Lua 5.4** via `sol2`. Users can create **Custom Series** inside the UI or inside a `.xml` layout file. For example, computing the 3D accelerometer magnitude $\|\mathbf{a}\|_2$ or a first-order IIR exponential smoothing filter directly inside PlotJuggler:

```lua
-- PlotJuggler Reactive Lua Function: 3D Acceleration Norm
-- Input globals bound in PlotJuggler: v1 = ax, v2 = ay, v3 = az
return math.sqrt(v1*v1 + v2*v2 + v3*v3)
```

### 5.2 Native C++ Qt Plugin Architecture
PlotJuggler uses Qt's `QPluginLoader` macro system (`QT_BEGIN_NAMESPACE` / `Q_PLUGIN_METADATA` / `Q_INTERFACES`). There are four primary plugin base classes in `include/PlotJuggler/`:

| Base Class | Interface ID (`Q_DECLARE_INTERFACE`) | Responsibility |
| :--- | :--- | :--- |
| `PJ::DataLoader` | `"facontidavide.PlotJuggler3.DataLoader"` | Parses static files (e.g., custom binary IMU logs or EuRoC CSVs) and populates `PlotDataMapRef`. |
| `PJ::DataStreamer` | `"facontidavide.PlotJuggler3.DataStreamer"` | Connects to live hardware/network streams (e.g., serial IMU or UDP telemetry) and pushes points to `PlotDataMapRef` under a mutex lock. |
| `PJ::ToolboxPlugin` | `"facontidavide.PlotJuggler3.Toolbox"` | Opens a custom Dock/Dialog UI to inspect, filter, or compute new series (e.g., Allan Variance or Butterworth filtering) and write them back into `PlotDataMapRef`. |
| `PJ::TransformFunction_SISO` | `"facontidavide.PlotJuggler3.TransformFunction"` | Registers a reusable single-input single-output filter in the right-click *Apply filter to data* menu. |

### 5.3 How a Custom C++ Plugin Interacts with IMU Data (`TransformFunction_SISO` Blueprint)
Below is the architectural blueprint for a custom C++ PlotJuggler transform plugin (`ButterworthLowPassTransform`) that reads raw IMU `PlotData` points and outputs filtered `PlotData`:

```cpp
// Header sketch: butterworth_transform_plugin.h
#pragma once
#include <QtPlugin>
#include "PlotJuggler/transform_function.h"

class ButterworthLowPassPlugin : public PJ::TransformFunction_SISO
{
  Q_OBJECT
  Q_PLUGIN_METADATA(IID "facontidavide.PlotJuggler3.TransformFunction")
  Q_INTERFACES(PJ::TransformFunction)

public:
  ButterworthLowPassPlugin() = default;
  ~ButterworthLowPassPlugin() override = default;

  const char* name() const override { return "VIO Butterworth LowPass"; }

  void calculateNextPoint(size_t index,
                          const PJ::PlotData& src_data,
                          PJ::PlotData::Point& out_point) override
  {
    const auto& pt = src_data.at(index);
    out_point.x = pt.x;
    // Apply difference equation y[k] = b0*x[k] + b1*x[k-1] + ... - a1*y[k-1]
    out_point.y = stepIIRFilter(pt.y, index == 0);
  }
};
```

When compiled as a shared library (`.dll` on Windows) and placed into PlotJuggler's plugin folder, PlotJuggler discovers it at startup via `QPluginLoader`, making `"VIO Butterworth LowPass"` available on any plotted IMU axis.
