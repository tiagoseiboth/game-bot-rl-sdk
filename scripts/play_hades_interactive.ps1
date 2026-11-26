param(
    [switch]$Stochastic,
    [double]$Temperature = 1.0,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repoRoot "target\hades_bench\hades_bench.exe"
$combatManifest = Join-Path $repoRoot "artifacts\hades_bench\combat_bot\bot_manifest.json"
$buildManifest = Join-Path $repoRoot "artifacts\hades_bench\build_bot\bot_manifest.json"
$dylibPath = Join-Path $repoRoot "runtime\bin\onnxruntime.dll"
$combatLog = Join-Path $repoRoot "artifacts\hades_bench\interactive_combat.jsonl"
$buildLog = Join-Path $repoRoot "artifacts\hades_bench\interactive_build.jsonl"

if (-not (Test-Path $exePath)) {
    Write-Host "Compilando hades_bench.exe..." -ForegroundColor Cyan
    & (Join-Path $repoRoot "examples\hades_bench\build.ps1")
}

if (-not (Test-Path $combatManifest) -or -not (Test-Path $buildManifest)) {
    throw "Modelos nao encontrados em artifacts\hades_bench\{combat_bot,build_bot}\bot_manifest.json."
}

$argsList = @(
    "--mode", "play",
    "--combat-manifest", $combatManifest,
    "--build-manifest", $buildManifest,
    "--dylib", $dylibPath,
    "--combat-log", $combatLog,
    "--build-log", $buildLog,
    "--seed", "$Seed",
    "--temperature", "$Temperature"
)
if ($Stochastic) {
    $argsList += "--stochastic"
}

Write-Host "Abrindo Hades Bench Interativo (logs em interactive_combat.jsonl / interactive_build.jsonl)..." -ForegroundColor Green
& $exePath @argsList
