#!/usr/bin/env bash
set -euo pipefail

# Build script for PlotJuggler 4 Telemetry Grid Toolbox Plugin on Ubuntu Linux.
# Usage: ./build_linux.sh /path/to/plotjuggler-sdk

SDK_DIR="${1:-}"
if [ -z "$SDK_DIR" ]; then
  echo "Usage: $0 /path/to/plotjuggler-sdk"
  exit 1
fi

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPLOTJUGGLER_SDK_DIR="$SDK_DIR"
cmake --build build --parallel "$(nproc)"

TARGET_DIR="$HOME/.local/share/PlotJuggler/plugins/toolbox-telemetry-grid"
mkdir -p "$TARGET_DIR"
cp build/toolbox_telemetry_grid_plugin.so "$TARGET_DIR/"
cp manifest.json "$TARGET_DIR/"

echo "[OK] Installed PlotJuggler plugin to: $TARGET_DIR"
if command -v pj-plugin-check >/dev/null 2>&1; then
  pj-plugin-check "$HOME/.local/share/PlotJuggler/plugins"
fi
