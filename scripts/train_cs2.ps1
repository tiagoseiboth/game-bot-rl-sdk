param(
    [int]$Workers = 4,
    [int]$CombatSteps = 160000,
    [int]$BuySteps = 16384,
    [int]$EvalMatches = 30,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repoRoot "target\cs2_bench\cs2_bench.exe"
$combatDir = Join-Path $repoRoot "artifacts\cs2_bench\combat_bot"
$buyDir = Join-Path $repoRoot "artifacts\cs2_bench\buy_bot"
$combatManifest = Join-Path $combatDir "bot_manifest.json"
$buyManifest = Join-Path $buyDir "bot_manifest.json"
$dylibPath = Join-Path $repoRoot "runtime\bin\onnxruntime.dll"
$combatLog = Join-Path $repoRoot "artifacts\cs2_bench\combat_decisions.jsonl"
$buyLog = Join-Path $repoRoot "artifacts\cs2_bench\buy_decisions.jsonl"

Write-Host "1/4 Compilando cs2_bench e executando testes C++..." -ForegroundColor Cyan
& (Join-Path $repoRoot "examples\cs2_bench\build.ps1")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:UV_CACHE_DIR = Join-Path $repoRoot ".cache\uv"
$env:ORT_DYLIB_PATH = $dylibPath
$env:PATH = "C:\Users\tiago\.local\bin;$env:PATH"

Push-Location (Join-Path $repoRoot "python")
try {
    Write-Host "2/4 Treinando cs2_combat_bot ($CombatSteps steps)..." -ForegroundColor Cyan
    & uv run gamebot-train `
        --worker-cmd "`"$exePath`" --mode bridge-combat" `
        --workers $Workers `
        --total-steps $CombatSteps `
        --rollout-steps 128 `
        --lr 3e-4 `
        --ent-coef 0.01 `
        --hidden-sizes 128 128 `
        --seed $Seed `
        --out-dir $combatDir
    if ($LASTEXITCODE -ne 0) { throw "Falha no treinamento do cs2_combat_bot" }

    Write-Host "3/4 Treinando cs2_buy_bot ($BuySteps steps)..." -ForegroundColor Cyan
    & uv run gamebot-train `
        --worker-cmd "`"$exePath`" --mode bridge-buy --combat-manifest `"$combatManifest`" --dylib `"$dylibPath`"" `
        --workers $Workers `
        --total-steps $BuySteps `
        --rollout-steps 64 `
        --lr 3e-4 `
        --ent-coef 0.01 `
        --hidden-sizes 64 64 `
        --seed ($Seed + 100) `
        --out-dir $buyDir
    if ($LASTEXITCODE -ne 0) { throw "Falha no treinamento do cs2_buy_bot" }
} finally {
    Pop-Location
}

Write-Host "4/4 Avaliando Full SDK vs Ablation vs Baseline ($EvalMatches partidas)..." -ForegroundColor Green
& $exePath `
    --mode eval `
    --combat-manifest $combatManifest `
    --buy-manifest $buyManifest `
    --dylib $dylibPath `
    --combat-log $combatLog `
    --buy-log $buyLog `
    --episodes $EvalMatches `
    --seed $Seed
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
