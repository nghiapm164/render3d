# Render3D - create the development environment (Windows, Python 3.12).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup_dev.ps1 [-WithTools]
param([switch]$WithTools)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment .venv ..."
    py -3.12 -m venv .venv
}
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements-dev.txt
& $py scripts\make_icon.py
if ($WithTools) {
    & $py -m render3d tools install
}
Write-Host ""
Write-Host "Done. Run the app:      .venv\Scripts\python.exe -m render3d"
Write-Host "Run the tests:          .venv\Scripts\python.exe -m pytest"
Write-Host "Download COLMAP/OpenMVS: .venv\Scripts\python.exe -m render3d tools install"
