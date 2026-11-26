param(
    [string]$OutDir = "e:\IA\runtime\bin",
    [string]$NugetVersion = "1.24.4"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$capiDir = "e:\IA\python\.venv\Lib\site-packages\onnxruntime\capi"
$dlls = @("onnxruntime.dll", "onnxruntime_providers_shared.dll", "DirectML.dll")
$copied = @()

foreach ($dll in $dlls) {
    $src = Join-Path $capiDir $dll
    if (Test-Path $src) {
        Copy-Item -Force $src (Join-Path $OutDir $dll)
        $copied += $dll
        Write-Output "Staged $dll from venv capi -> $OutDir"
    }
}

if (-not (Test-Path (Join-Path $OutDir "onnxruntime.dll")) -or -not (Test-Path (Join-Path $OutDir "DirectML.dll"))) {
    Write-Output "Missing standalone DLLs in venv capi; downloading Microsoft.ML.OnnxRuntime.DirectML ($NugetVersion) from NuGet..."
    $tmpDir = Join-Path $env:TEMP "ort_dml_nuget_$NugetVersion"
    $zipPath = "$tmpDir.zip"
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$NugetVersion" -OutFile $zipPath
    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
    $nativeDir = Join-Path $tmpDir "runtimes\win-x64\native"
    Get-ChildItem -Path $nativeDir -Filter "*.dll" | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $OutDir $_.Name)
        Write-Output "Staged $($_.Name) from NuGet -> $OutDir"
    }
    Remove-Item -Force $zipPath -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}

$finalDlls = Get-ChildItem -Path $OutDir -Filter "*.dll" | Select-Object Name, Length, LastWriteTime
if (-not ($finalDlls | Where-Object { $_.Name -eq "onnxruntime.dll" }) -or -not ($finalDlls | Where-Object { $_.Name -eq "DirectML.dll" })) {
    throw "Failed to stage required onnxruntime.dll and DirectML.dll in $OutDir"
}
$finalDlls
