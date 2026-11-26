param(
    [int]$Workers = 4,
    [int]$TotalSteps = 16384,
    [int]$Seed = 7,
    [string]$OutDir = "e:\IA\artifacts\hades_bench\combat_bot_live"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repoRoot "target\hades_bench\hades_bench.exe"
if (-not (Test-Path $exePath)) {
    Write-Host "Compilando hades_bench.exe..." -ForegroundColor Cyan
    & (Join-Path $repoRoot "examples\hades_bench\build.ps1")
}

$env:UV_CACHE_DIR = Join-Path $repoRoot ".cache\uv"
$env:PATH = "C:\Users\tiago\.local\bin;$env:PATH"

$headlessCmd = "`"$exePath`" --mode bridge-combat"
$visualCmd = "`"$exePath`" --mode bridge-visual --steps-per-frame 8"

Write-Host "Iniciando treinamento PPO com worker 0 visual + $($Workers - 1) workers headless..." -ForegroundColor Green
Push-Location (Join-Path $repoRoot "python")
try {
    & uv run gamebot-train `
        --worker-cmd $headlessCmd `
        --visual-worker-cmd $visualCmd `
        --workers $Workers `
        --total-steps $TotalSteps `
        --rollout-steps 256 `
        --hidden-sizes 128 128 `
        --seed $Seed `
        --out-dir $OutDir
} finally {
    Pop-Location
}
