<#
.SYNOPSIS
    Build script for PlotJuggler 4 Telemetry Grid Toolbox Plugin on Windows (MSVC + Qt6 + CMake).
.EXAMPLE
    .\build_windows.ps1 -SdkDir "C:\PlotJuggler\sdk" -QtPrefix "C:\Qt\6.6.3\msvc2019_64"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$SdkDir,

    [Parameter(Mandatory = $false)]
    [string]$QtPrefix = $env:CMAKE_PREFIX_PATH,

    [Parameter(Mandatory = $false)]
    [string]$BuildType = "Release"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $SdkDir)) {
    throw "PlotJuggler SDK directory not found: $SdkDir"
}

$cmakeArgs = @(
    "-S", ".",
    "-B", "build-win",
    "-DCMAKE_BUILD_TYPE=$BuildType",
    "-DPLOTJUGGLER_SDK_DIR=$SdkDir"
)
if ($QtPrefix) {
    $cmakeArgs += "-DCMAKE_PREFIX_PATH=$QtPrefix"
}

cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build build-win --config $BuildType --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$targetDir = Join-Path $env:LOCALAPPDATA "PlotJuggler\plugins\toolbox-telemetry-grid"
New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

$dllCandidates = @(
    "build-win\$BuildType\toolbox_telemetry_grid_plugin.dll",
    "build-win\toolbox_telemetry_grid_plugin.dll"
)
$builtDll = $dllCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $builtDll) {
    throw "Built DLL not found in build-win."
}

Copy-Item $builtDll -Destination $targetDir -Force
Copy-Item "manifest.json" -Destination $targetDir -Force

Write-Host "[OK] Installed PlotJuggler Windows plugin to: $targetDir"
