param(
    [switch]$Stochastic,
    [double]$Temperature = 1.0,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repoRoot "target\cs2_bench\cs2_bench.exe"
$combatManifest = Join-Path $repoRoot "artifacts\cs2_bench\combat_bot\bot_manifest.json"
$buyManifest = Join-Path $repoRoot "artifacts\cs2_bench\buy_bot\bot_manifest.json"
$dylibPath = Join-Path $repoRoot "runtime\bin\onnxruntime.dll"
$combatLog = Join-Path $repoRoot "artifacts\cs2_bench\interactive_combat.jsonl"
$buyLog = Join-Path $repoRoot "artifacts\cs2_bench\interactive_buy.jsonl"

if (-not (Test-Path $exePath)) {
    Write-Host "Compilando cs2_bench.exe..." -ForegroundColor Cyan
    & (Join-Path $repoRoot "examples\cs2_bench\build.ps1")
}

if (-not (Test-Path $combatManifest) -or -not (Test-Path $buyManifest)) {
    throw "Modelos CS2 nao encontrados. Execute scripts\train_cs2.ps1 primeiro."
}

$argsList = @(
    "--mode", "play",
    "--combat-manifest", $combatManifest,
    "--buy-manifest", $buyManifest,
    "--dylib", $dylibPath,
    "--combat-log", $combatLog,
    "--buy-log", $buyLog,
    "--seed", "$Seed",
    "--temperature", "$Temperature"
)
if ($Stochastic) {
    $argsList += "--stochastic"
}

Write-Host "Abrindo Counter-Strike 2 Bench Interativo (2v2 Bombsite A)..." -ForegroundColor Green
& $exePath @argsList
