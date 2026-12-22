# Render3D - build the portable Windows package (dist\Render3D + zip).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\build.ps1 [-SkipTests] [-WithTools]
#   -WithTools : copy the installed tools\ folder (COLMAP/OpenMVS) into the package and add
#                redist\vc_redist.x64.exe (Microsoft Visual C++ Redistributable, signature checked)
#                so the server does not need Internet access.
param([switch]$SkipTests, [switch]$WithTools)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$version = (& $py -c "import render3d; print(render3d.__version__)").Trim()

if (-not $SkipTests) {
    & $py -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw "Tests failed - fix them or use -SkipTests" }
}

& $py -m PyInstaller packaging\render3d.spec --noconfirm --clean --distpath dist --workpath build
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$out = Join-Path $root "dist\Render3D"
Copy-Item README.md $out -Force
New-Item -ItemType Directory -Force (Join-Path $out "docs") | Out-Null
Copy-Item docs\HUONG_DAN_SU_DUNG.md, docs\THIET_KE.md (Join-Path $out "docs") -Force
New-Item -ItemType Directory -Force (Join-Path $out "licenses") | Out-Null
Copy-Item packaging\licenses\* (Join-Path $out "licenses") -Force
if ($WithTools) {
    if (-not (Test-Path "tools\colmap")) { throw "tools\ is empty - run: python -m render3d tools install" }
    robocopy tools (Join-Path $out "tools") /E /XD _download /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying tools failed" }
    $redist = Join-Path $out "redist"
    New-Item -ItemType Directory -Force $redist | Out-Null
    $vc = Join-Path $redist "vc_redist.x64.exe"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://aka.ms/vc14/vc_redist.x64.exe" -OutFile $vc -UseBasicParsing
    $sig = Get-AuthenticodeSignature -LiteralPath $vc
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") {
        Remove-Item $vc -Force
        throw "vc_redist.x64.exe signature check failed"
    }
    Write-Host ("VC++ Redistributable " + (Get-Item $vc).VersionInfo.ProductVersion + " added to redist\")
}

# Smoke test of the packaged executables
& (Join-Path $out "render3d-cli.exe") --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "render3d-cli.exe does not start" }
$st = Join-Path $root "build\selftest"
if (Test-Path $st) { Remove-Item $st -Recurse -Force }
$proc = Start-Process -FilePath (Join-Path $out "Render3D.exe") -ArgumentList @("--selftest", "`"$st`"") -PassThru
$null = $proc.Handle
if (-not $proc.WaitForExit(180000)) {
    $proc.Kill()
    throw "Render3D.exe selftest hung (modal dialog?)"
}
$json = Join-Path $st "selftest.json"
$rep = $null
if (Test-Path $json) {
    Get-Content $json -Encoding UTF8
    $rep = Get-Content $json -Raw -Encoding UTF8 | ConvertFrom-Json
}
if ($proc.ExitCode -eq 3 -and $rep -and $rep.gl_ok -eq $false) {
    Write-Warning "Selftest: OpenGL not usable on this build machine (3D view will fall back to preview images)"
} elseif ($proc.ExitCode -ne 0 -or -not $rep) {
    throw ("Render3D.exe selftest failed (exit " + $proc.ExitCode + "), see " + $st + " and %APPDATA%\Render3D\crash.log")
}
if (-not $rep.vc_runtime.bundled_complete) { throw "Bundled VC++ runtime (_internal\vcrt) is incomplete" }

$zip = Join-Path $root ("dist\Render3D-" + $version + "-win64.zip")
if (Test-Path $zip) { Remove-Item $zip -Force }
# Zip the folder CONTENTS (no top-level folder): extracting into D:\Render3D gives D:\Render3D\Render3D.exe
Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip -CompressionLevel Optimal
Write-Host ""
Write-Host ("Package: " + $zip)
