$ErrorActionPreference = "Stop"

$env:Path = "$env:USERPROFILE\.cargo\bin;C:\Users\tiago\.local\bin;" + $env:Path
Set-Location "e:\IA"

cargo build -p bot-ffi --release
if ($LASTEXITCODE -ne 0) { throw "cargo build -p bot-ffi --release failed" }

if (-not (Test-Path "e:\IA\runtime\bin\onnxruntime.dll")) {
    powershell -ExecutionPolicy Bypass -File "e:\IA\scripts\sync_ort_dlls.ps1"
}

$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw "VS Build Tools not found" }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }

$outDir = "e:\IA\target\hades_bench"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$compileCmd = "`"$vcvars`" && cl /nologo /std:c++17 /EHsc /O2 /W4 /WX /I `"e:\IA\crates\bot-ffi\include`" `"e:\IA\examples\hades_bench\main.cpp`" /Fe:`"$outDir\hades_bench.exe`" /Fo:`"$outDir\main.obj`" /link `"e:\IA\target\release\bot_ffi.dll.lib`" ws2_32.lib user32.lib gdi32.lib"
cmd /c $compileCmd
if ($LASTEXITCODE -ne 0) { throw "MSVC cl.exe compilation failed" }

Copy-Item -Force "e:\IA\target\release\bot_ffi.dll" $outDir
foreach ($dll in @("onnxruntime.dll", "DirectML.dll", "onnxruntime_providers_shared.dll")) {
    $src = Join-Path "e:\IA\runtime\bin" $dll
    if (Test-Path $src) {
        Copy-Item -Force $src $outDir
    }
}

& "$outDir\hades_bench.exe" --mode test
if ($LASTEXITCODE -ne 0) { throw "hades_bench.exe --mode test failed with code $LASTEXITCODE" }
