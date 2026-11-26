$ErrorActionPreference = "Stop"

$env:Path = "$env:USERPROFILE\.cargo\bin;C:\Users\tiago\.local\bin;" + $env:Path
$env:UV_CACHE_DIR = "e:\IA\.cache\uv"

Set-Location "e:\IA"
$fixtureManifest = "e:\IA\target\test_fixtures\ort\discrete\bot_manifest.json"
if (-not (Test-Path $fixtureManifest)) {
    Push-Location "e:\IA\python"
    uv run python ..\crates\bot-runtime-ort\tests\generate_fixture.py
    Pop-Location
}

cargo build -p bot-ffi --release
if ($LASTEXITCODE -ne 0) { throw "cargo build -p bot-ffi --release failed" }

$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw "VS Build Tools not found" }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }

$demoDir = "e:\IA\target\c_ffi_demo"
New-Item -ItemType Directory -Force -Path $demoDir | Out-Null

$compileCmd = "`"$vcvars`" && cl /nologo /W4 /WX /I `"e:\IA\crates\bot-ffi\include`" `"e:\IA\examples\c_ffi_demo\main.c`" /Fe:`"$demoDir\c_ffi_demo.exe`" /Fo:`"$demoDir\main.obj`" /link `"e:\IA\target\release\bot_ffi.dll.lib`""
cmd /c $compileCmd
if ($LASTEXITCODE -ne 0) { throw "MSVC cl.exe compilation failed" }

Copy-Item -Force "e:\IA\target\release\bot_ffi.dll" $demoDir
foreach ($dll in @("onnxruntime.dll", "DirectML.dll", "onnxruntime_providers_shared.dll")) {
    $src = Join-Path "e:\IA\runtime\bin" $dll
    if (Test-Path $src) {
        Copy-Item -Force $src $demoDir
    }
}

& "$demoDir\c_ffi_demo.exe" $fixtureManifest "$demoDir\onnxruntime.dll"
if ($LASTEXITCODE -ne 0) { throw "c_ffi_demo.exe exited with code $LASTEXITCODE" }
