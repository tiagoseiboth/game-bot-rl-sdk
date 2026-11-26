# Generic Game Bot SDK Implementation Plan

> **Execution:** Follow this plan task-by-task within the user-authorized scope. If the installed environment provides an executing-plans skill, read it before use; this catalog entry does not bundle that dependency.

**Goal:** Build a generic, embedded ML/RL Game Bot SDK with a Python (PyTorch) PPO training pipeline, a Rust + C-ABI ONNX Runtime inference engine (CPU default + Windows DirectML GPU on demand for AMD Radeon RX 9060 XT), action-probability decision logging, and full validation across two contrasting example games (`arena_2d` and `tactical_turn`) plus a C/C++ FFI consumer (`c_ffi_demo`).

**Architecture:** Monorepo in `e:\IA` separating engine-agnostic Rust contracts (`bot-core`), ONNX Runtime backend (`bot-runtime-ort` using `ort` with `load-dynamic` + `directml`), TCP loopback binary training bridge (`bot-bridge`), panic-free C-ABI bindings (`bot-ffi` + `cbindgen` → `gamebot.h`), and a Python 3.12 `uv` training package (`gamebot_train`). Training exports `model.onnx` (with embedded `RunningMeanStd` normalization and raw `logits`/`mean`+`log_std` outputs) plus a SHA-256-verified `bot_manifest.json`, giving the native Rust runtime full control over action masking, temperature, deterministic RNG, fallback safety, and probability decision inspection.

**Tech Stack:** Rust (stable via `rustup`, Cargo workspace, `ort` 2.0.0-rc.15 with `load-dynamic` + `directml` + `ndarray`, `cbindgen`, `serde`, `serde_json`, `sha2`, `rand_chacha`, `thiserror`), C/C++ (MSVC Build Tools 2022 `cl.exe`), Python 3.12 + `uv` (`torch`, `numpy`, `onnx`, `onnxscript`, `onnxruntime-directml`, `pydantic`, `pytest`, `ruff`, `mypy`), Git.

---

## Environment Baseline & Disk Budget

Verified on the local Windows machine prior to execution:
- **Privileges & Package Manager:** `IsAdmin: True`, `winget` available (`C:\Users\tiago\AppData\Local\Microsoft\WindowsApps\winget.exe`).
- **Python Ecosystem:** `Python 3.12.10` (`C:\Users\tiago\AppData\Local\Programs\Python\Python312\python.exe`), `uv 0.13.10` (`C:\Users\tiago\.local\bin\uv.exe`).
- **GPU:** `AMD Radeon RX 9060 XT` (DirectX 12 / DirectML compatible; no NVIDIA/CUDA driver).
- **Disk Space:** `C: 23.08 GB` free, `E: 34.34 GB` free. Keep `.venv`, `target/`, exported models, and runtime DLLs under `e:\IA` to preserve space on `C:`.
- **Missing Toolchains (installed in Task 1):** `Git.Git`, `Microsoft.VisualStudio.2022.BuildTools` (`VCTools` workload), `Rustlang.Rustup`.

**Skills Referenced During Execution:** `@rust-pro`, `@python-pro`, `@ml-engineer`, `@game-development`, `@test-driven-development`, `@verification-before-completion`.

---

## Fase 0 — Ambiente, Toolchains e Esqueleto do Monorepo

### Task 1: Instalar Toolchains Nativas (`Git`, `VS 2022 Build Tools`, `Rustup`) e Inicializar Repositório Git

**Files:**
- Create: `e:\IA\.gitignore`
- Verify: `e:\IA\docs\design.md`
- Verify: `e:\IA\docs\plans\2026-11-26-generic-game-bot-sdk.md`

**Step 1: Install Git, Visual Studio 2022 Build Tools (C/C++), and Rustup via `winget`**

Run in an elevated PowerShell session:
```powershell
winget install --id Git.Git -e --accept-package-agreements --accept-source-agreements
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--wait --quiet --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
```
Expected: Exit code 0 (or 3010 if reboot-pending; reload PATH before next step). If `rustc` is installed via `rustup`, ensure the default MSVC toolchain is configured:
```powershell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
rustup default stable-x86_64-pc-windows-msvc
```

**Step 2: Verify installed toolchains (`git`, `rustc`, `cargo`, `cl.exe`)**

Run:
```powershell
git --version
rustc --version
cargo --version
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
```
Expected: All 4 commands succeed, printing Git 2.x, Rust 1.8x+/stable, Cargo 1.8x+, and a valid VS 2022 BuildTools path containing `VC\Tools\MSVC\...\bin\Hostx64\x64\cl.exe`.

**Step 3: Initialize Git repository and create `e:\IA\.gitignore`**

Create `e:\IA\.gitignore`:
```gitignore
/target/
**/target/
python/.venv/
python/__pycache__/
**/__pycache__/
*.pyc
*.pyo
.pytest_cache/
.mypy_cache/
.ruff_cache/
runtime/bin/*.dll
artifacts/runs/
*.jsonl
*.onnx.data
```

Run:
```powershell
cd e:\IA
git init
git status
```
Expected: Initialized empty Git repository in `E:/IA/.git/` with `docs/` and `.gitignore` untracked.

**Step 4: Commit initial documentation and `.gitignore`**

```powershell
git add .gitignore docs/design.md docs/plans/2026-11-26-generic-game-bot-sdk.md
git commit -m "docs: add validated design spec and implementation plan"
```
Expected: Clean working tree (`git status` reports nothing to commit).

---

### Task 2: Inicializar Cargo Workspace, Pacote Python (`uv`) e Sincronização de DLLs DirectML

**Files:**
- Create: `e:\IA\Cargo.toml`
- Create: `e:\IA\python\pyproject.toml`
- Create: `e:\IA\scripts\sync_ort_dlls.ps1`
- Create: `e:\IA\python\gamebot_train\__init__.py`

**Step 1: Create root `e:\IA\Cargo.toml`**

```toml
[workspace]
resolver = "2"
members = [
    "crates/bot-core",
    "crates/bot-runtime-ort",
    "crates/bot-bridge",
    "crates/bot-ffi",
    "examples/arena_2d",
    "examples/tactical_turn",
    "examples/bench_inference",
]

[workspace.package]
version = "0.1.0"
edition = "2021"
license = "MIT OR Apache-2.0"

[workspace.dependencies]
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
sha2 = "0.10"
hex = "0.4"
rand = "0.8"
rand_chacha = "0.3"
thiserror = "2.0"
ort = { version = "2.0.0-rc.15", default-features = false, features = ["std", "load-dynamic", "directml", "ndarray"] }
ndarray = "0.17"
cbindgen = "0.28"
```

**Step 2: Create `e:\IA\python\pyproject.toml` and minimal `python/gamebot_train/__init__.py`**

```toml
[project]
name = "gamebot-train"
version = "0.1.0"
description = "Python RL (PPO) training and ONNX export pipeline for the Generic Game Bot SDK"
requires-python = ">=3.12,<3.13"
dependencies = [
    "torch>=2.5.0",
    "numpy>=2.0.0",
    "onnx>=1.17.0",
    "onnxscript>=0.1.0",
    "onnxruntime-directml>=1.20.0",
    "pydantic>=2.9.0",
]

[project.scripts]
gamebot-train = "gamebot_train.cli:main"

[dependency-groups]
dev = [
    "pytest>=8.3.0",
    "ruff>=0.8.0",
    "mypy>=1.13.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["gamebot_train"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.mypy]
python_version = "3.12"
strict = true
```

`e:\IA\python\gamebot_train\__init__.py`:
```python
"""Generic Game Bot SDK training and ONNX export package."""

__version__ = "0.1.0"
```

**Step 3: Sync Python environment with `uv` and verify DirectML provider**

Run:
```powershell
cd e:\IA\python
uv sync
uv run python -c "import torch, onnx, onnxruntime as ort; print('torch:', torch.__version__); print('ort:', ort.__version__); print('providers:', ort.get_available_providers())"
```
Expected: `uv sync` installs dependencies cleanly into `e:\IA\python\.venv`; output shows `DmlExecutionProvider` and `CPUExecutionProvider` in `providers`.

**Step 4: Create `e:\IA\scripts\sync_ort_dlls.ps1` and verify `ORT_API_VERSION` alignment**

The `ort` crate (`load-dynamic`) loads `onnxruntime.dll` at runtime via `ORT_DYLIB_PATH` or executable directory, and requires `onnxruntime.dll` to implement the exact `ORT_API_VERSION` expected by `ort` (e.g., ORT 1.24 / 1.31 depending on `ort` release candidate). Write `e:\IA\scripts\sync_ort_dlls.ps1` to stage `onnxruntime.dll` and `DirectML.dll` into `e:\IA\runtime\bin\` (preferring the matching `Microsoft.ML.OnnxRuntime.DirectML` binary or verified `.venv\Lib\site-packages\onnxruntime\capi\` DLLs if versions match):

```powershell
param(
    [string]$OutDir = "e:\IA\runtime\bin"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$capiDir = "e:\IA\python\.venv\Lib\site-packages\onnxruntime\capi"
$dlls = @("onnxruntime.dll", "onnxruntime_providers_shared.dll", "DirectML.dll")
foreach ($dll in $dlls) {
    $src = Join-Path $capiDir $dll
    if (Test-Path $src) {
        Copy-Item -Force $src (Join-Path $OutDir $dll)
        Write-Output "Staged $dll -> $OutDir"
    } else {
        Write-Warning "Not found in venv capi: $src"
    }
}
Get-ChildItem $OutDir | Select-Object Name, Length, LastWriteTime
```

Run:
```powershell
powershell -ExecutionPolicy Bypass -File e:\IA\scripts\sync_ort_dlls.ps1
```
Expected: `onnxruntime.dll` and `DirectML.dll` staged in `e:\IA\runtime\bin\` (Note: in Task 6, when compiling `bot-runtime-ort`, verify `ort` initializes cleanly against this `onnxruntime.dll` or pin `ort` / download matching `Microsoft.ML.OnnxRuntime.DirectML` NuGet package if `ORT_API_VERSION` differs).

**Step 5: Commit workspace skeleton**

```powershell
cd e:\IA
git add Cargo.toml python/pyproject.toml python/gamebot_train/__init__.py scripts/sync_ort_dlls.ps1
git commit -m "chore: initialize Cargo workspace, uv Python package, and DirectML DLL staging script"
```

---

## Fase 1 — Núcleo Agnóstico Rust (`crates/bot-core`) [TDD]

### Task 3: Contrato Versionado (`BotManifest`, `BotSpec`, `ActionSpec`, Validação SHA-256)

**Skills:** `@rust-pro`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-core\Cargo.toml`
- Create: `e:\IA\crates\bot-core\src\lib.rs`
- Create: `e:\IA\crates\bot-core\src\error.rs`
- Create: `e:\IA\crates\bot-core\src\spec.rs`
- Create: `e:\IA\crates\bot-core\src\manifest.rs`
- Create: `e:\IA\crates\bot-core\tests\manifest_tests.rs`

**Step 1: Write `crates/bot-core/Cargo.toml` and stub `lib.rs` enough to compile tests**

```toml
[package]
name = "bot-core"
version.workspace = true
edition.workspace = true
license.workspace = true

[dependencies]
serde.workspace = true
serde_json.workspace = true
sha2.workspace = true
hex.workspace = true
rand.workspace = true
rand_chacha.workspace = true
thiserror.workspace = true
```

**Step 2: Write the failing manifest & contract tests (`crates/bot-core/tests/manifest_tests.rs`)**

```rust
use bot_core::error::CoreError;
use bot_core::manifest::{BotManifest, CURRENT_SCHEMA_VERSION};
use bot_core::spec::{ActionSpec, BotSpec, DefaultSafeAction};
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[test]
fn rejects_unsupported_schema_version() {
    let model_bytes = b"fake-onnx-bytes";
    let json = format!(
        r#"{{
            "schema_version": 999,
            "model_file": "model.onnx",
            "model_sha256": "{}",
            "spec": {{
                "obs_dim": 4,
                "action_spec": {{ "kind": "Discrete", "n": 3 }},
                "action_labels": ["idle", "move", "attack"],
                "default_safe_action": {{ "discrete": [0], "continuous": [] }}
            }}
        }}"#,
        sha256_hex(model_bytes)
    );
    let err = BotManifest::from_json_and_verify(&json, model_bytes).unwrap_err();
    assert!(matches!(err, CoreError::UnsupportedSchemaVersion(999)));
}

#[test]
fn rejects_model_sha256_mismatch() {
    let model_bytes = b"actual-onnx";
    let json = format!(
        r#"{{
            "schema_version": {CURRENT_SCHEMA_VERSION},
            "model_file": "model.onnx",
            "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
            "spec": {{
                "obs_dim": 4,
                "action_spec": {{ "kind": "Discrete", "n": 2 }},
                "action_labels": ["wait", "act"],
                "default_safe_action": {{ "discrete": [0], "continuous": [] }}
            }}
        }}"#
    );
    let err = BotManifest::from_json_and_verify(&json, model_bytes).unwrap_err();
    assert!(matches!(err, CoreError::ChecksumMismatch { .. }));
}

#[test]
fn rejects_invalid_continuous_bounds_and_invalid_safe_action() {
    let spec_bad_bounds = BotSpec {
        obs_dim: 4,
        action_spec: ActionSpec::Continuous {
            dim: 2,
            low: vec![1.0, -1.0],
            high: vec![0.0, 1.0],
        },
        action_labels: vec![],
        default_safe_action: DefaultSafeAction {
            discrete: vec![],
            continuous: vec![0.0, 0.0],
        },
    };
    assert!(spec_bad_bounds.validate().is_err());

    let spec_bad_safe = BotSpec {
        obs_dim: 4,
        action_spec: ActionSpec::Discrete { n: 3 },
        action_labels: vec!["a".into(), "b".into(), "c".into()],
        default_safe_action: DefaultSafeAction {
            discrete: vec![5],
            continuous: vec![],
        },
    };
    assert!(spec_bad_safe.validate().is_err());
}

#[test]
fn loads_valid_hybrid_manifest_and_computes_mask_size() {
    let model_bytes = b"valid-onnx-payload";
    let digest = sha256_hex(model_bytes);
    let json = format!(
        r#"{{
            "schema_version": {CURRENT_SCHEMA_VERSION},
            "model_file": "model.onnx",
            "model_sha256": "{digest}",
            "spec": {{
                "obs_dim": 16,
                "action_spec": {{
                    "kind": "Hybrid",
                    "discrete_branches": [2],
                    "continuous_dim": 2,
                    "low": [-1.0, -1.0],
                    "high": [1.0, 1.0]
                }},
                "action_labels": ["idle", "dash"],
                "default_safe_action": {{ "discrete": [0], "continuous": [0.0, 0.0] }}
            }}
        }}"#
    );
    let manifest = BotManifest::from_json_and_verify(&json, model_bytes).unwrap();
    assert_eq!(manifest.spec.action_mask_size(), 2);
    assert_eq!(manifest.spec.total_discrete_logits(), 2);
    assert_eq!(manifest.spec.continuous_dim(), 2);
}
```

**Step 3: Run test to verify it fails (RED)**

Run: `cargo test -p bot-core --test manifest_tests`
Expected: FAIL because `error`, `spec`, and `manifest` modules do not exist yet.

**Step 4: Implement `error.rs`, `spec.rs`, `manifest.rs`, and `lib.rs` cleanly**

Implement:
- `CoreError` (`UnsupportedSchemaVersion(u32)`, `InvalidManifest(String)`, `InvalidSpec(String)`, `ChecksumMismatch { expected, actual }`, `DimensionMismatch { expected, actual }`, `BackendFailure(String)`, `Io(#[from] std::io::Error)`).
- `ActionSpec` (`#[serde(tag = "kind")]` with `Discrete { n: usize }`, `MultiDiscrete { branches: Vec<usize> }`, `Continuous { dim: usize, low: Vec<f32>, high: Vec<f32> }`, `Hybrid { discrete_branches: Vec<usize>, continuous_dim: usize, low: Vec<f32>, high: Vec<f32> }`), helper methods `discrete_branches()`, `total_discrete_logits()`, `action_mask_size()`, `continuous_dim()`, `continuous_bounds()`, and full `validate()`.
- `BotSpec` validating `obs_dim > 0`, `action_spec.validate()`, `action_labels` length (empty allowed or equal to `total_discrete_logits()`), and `default_safe_action` indices/bounds.
- `BotManifest` with `CURRENT_SCHEMA_VERSION = 1`, `from_json_and_verify`, and `load_from_path(manifest_path: &Path)`.

**Step 5: Run tests to verify PASS (GREEN)**

Run: `cargo test -p bot-core --test manifest_tests`
Expected: `4 passed; 0 failed`.

---

### Task 4: Amostragem Determinística, Action Masking, Validação de Floats e `DecisionInspector`

**Skills:** `@rust-pro`, `@ai-agents-architect`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-core\src\policy.rs`
- Create: `e:\IA\crates\bot-core\src\inspector.rs`
- Modify: `e:\IA\crates\bot-core\src\lib.rs`
- Create: `e:\IA\crates\bot-core\tests\policy_inspector_tests.rs`

**Step 1: Write failing tests (`crates/bot-core/tests/policy_inspector_tests.rs`)**

Cover these exact behaviors:
1. `masked_softmax_ignores_blocked_actions_and_handles_large_logits`: logits `[10000.0, 10001.0, 10002.0]` with mask `[1, 0, 1]` yields `probs[1] == 0.0`, finite sum `1.0`, and `probs[2] > probs[0]`.
2. `all_zero_mask_triggers_safe_action_and_logs_fallback`: mask `[0, 0, 0]` selects `default_safe_action` with `DecisionReason::Fallback(FallbackCause::AllActionsMasked)` and zero probabilities.
3. `nan_or_inf_in_logits_or_obs_triggers_safe_fallback`: `f32::NAN` or `f32::INFINITY` returns `default_safe_action` and logs `DecisionReason::Fallback(FallbackCause::InvalidFloat)`.
4. `stochastic_sampling_is_deterministic_given_same_seed`: two independent runs with seed `42` and temperature `1.0` pick identical action sequences and record `DecisionReason::SampledByProbability`.
5. `inspector_records_top_k_labels_entropy_and_writes_jsonl`: `InspectLevel::FullDistribution` populates `probs`, `top_k` sorted descending with labels from `BotSpec`, Shannon `entropy >= 0.0`, `chosen_prob`, and writes valid JSON lines to a temp file + ring buffer.
6. `continuous_head_clamps_to_bounds_and_records_mean_std_log_prob`: continuous output outside `[low, high]` is clamped strictly within bounds and `DecisionRecord` captures `mean`, `std`, and `log_prob`.

**Step 2: Run test to verify it fails (RED)**

Run: `cargo test -p bot-core --test policy_inspector_tests`
Expected: FAIL (`policy` and `inspector` modules not defined).

**Step 3: Implement `policy.rs` and `inspector.rs`**

Key contracts to implement:
- `PolicyMode`: `Greedy`, `Stochastic { temperature: f32 }` (enforce `temperature > 1e-4`, else treat as `Greedy`).
- `InspectLevel`: `Off`, `Summary`, `FullDistribution`.
- `FallbackCause`: `InvalidFloat`, `AllActionsMasked`, `BackendError`, `DimensionMismatch`.
- `DecisionReason`: `GreedyMaxProb`, `SampledByProbability`, `ReusedBetweenDecisionTicks`, `Fallback(FallbackCause)`.
- `DiscreteBranchRecord`: `branch_index`, `chosen_action`, `chosen_label`, `chosen_prob`, `entropy`, `top_k: Vec<ActionProbEntry>`, optional `probs: Vec<f32>`, optional `action_mask: Vec<u8>`.
- `ContinuousDecisionRecord`: `mean: Vec<f32>`, `std: Vec<f32>`, `sampled_action: Vec<f32>`, `log_prob: f32`.
- `DecisionRecord`: `tick`, `agent_id`, `backend_used`, `latency_us`, `policy_mode`, `reason`, `discrete_branches`, `continuous`.
- `DecisionInspector`: bounded ring buffer (`capacity`), optional `BufWriter<File>` for JSONL output, optional callback `Box<dyn Fn(&DecisionRecord) + Send + Sync>`, optional `agent_filter` and `tick_stride`. Zero heap allocations per step when `level == InspectLevel::Off`.

**Step 4: Run tests to verify PASS (GREEN)**

Run: `cargo test -p bot-core --test policy_inspector_tests`
Expected: `6 passed; 0 failed`.

**Step 5: Commit Tasks 3–4**

```powershell
git add crates/bot-core
git commit -m "feat(bot-core): add BotManifest validation, deterministic masked policy, and DecisionInspector"
```

---

### Task 5: Trait `InferenceBackend` e `BotRuntime` Multiagente em Lote

**Skills:** `@rust-pro`, `@game-development`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-core\src\backend.rs`
- Create: `e:\IA\crates\bot-core\src\runtime.rs`
- Modify: `e:\IA\crates\bot-core\src\lib.rs`
- Create: `e:\IA\crates\bot-core\tests\runtime_tests.rs`

**Step 1: Write failing tests (`crates/bot-core/tests/runtime_tests.rs`)**

Using a deterministic `StubBackend` implementing `InferenceBackend`:
1. `batches_multiple_agents_in_single_backend_call`: 4 agents stepped together invoke `infer_batch` exactly once with `batch_size == 4` and respect per-agent `action_mask`.
2. `decision_interval_ticks_reuses_last_action_between_ticks`: with `decision_interval_ticks = 3`, ticks `0`, `1`, `2` invoke `infer_batch` only on tick `0`, and ticks `1..=2` emit `DecisionReason::ReusedBetweenDecisionTicks` with cached actions.
3. `obs_nan_skips_corrupted_agent_or_falls_back_safely`: an agent with `NaN` in its observation vector receives `default_safe_action` and `Fallback(InvalidFloat)` without crashing the batch for other valid agents.
4. `backend_error_falls_back_gracefully_for_all_agents`: if `StubBackend` returns `Err(CoreError::BackendFailure(...))`, `step_batch` returns valid `default_safe_action` for every agent and logs `Fallback(BackendError)`.

**Step 2: Run test to verify it fails (RED)**

Run: `cargo test -p bot-core --test runtime_tests`
Expected: FAIL (`backend` and `runtime` modules not defined).

**Step 3: Implement `backend.rs` and `runtime.rs`**

Key contracts:
- `BackendKind`: `Cpu`, `DirectMl`, `Custom(&'static str)`.
- `RawPolicyOutput`: `logits: Vec<f32>` (flat `[B, total_discrete_logits]`), `mean: Vec<f32>`, `log_std: Vec<f32>` (flat `[B, continuous_dim]`), `backend_used: BackendKind`.
- `InferenceBackend` trait (`Send + Sync`): `fn infer_batch(&self, obs_flat: &[f32], batch_size: usize) -> Result<RawPolicyOutput, CoreError>;`.
- `BotRuntimeConfig`: `policy_mode: PolicyMode`, `seed: u64`, `decision_interval_ticks: u32` (default `1`), `inspector_config: InspectorConfig`.
- `AgentAction`: `discrete: Vec<i32>`, `continuous: Vec<f32>`, `reason: DecisionReason`.
- `BotRuntime`: owns `BotSpec`, `Box<dyn InferenceBackend>`, `ChaCha8Rng`, per-agent cached actions (`HashMap<u64, AgentAction>`), `DecisionInspector`, and `step_batch(tick, agent_ids, obs_flat, masks_flat, out_actions)`.

**Step 4: Run all `bot-core` tests (GREEN)**

Run: `cargo test -p bot-core`
Expected: All tests in `manifest_tests`, `policy_inspector_tests`, and `runtime_tests` pass (`0 failed`).

**Step 5: Commit**

```powershell
git add crates/bot-core
git commit -m "feat(bot-core): add InferenceBackend trait and batched multi-agent BotRuntime"
```

---

## Fase 2 — Runtime ONNX (`crates/bot-runtime-ort`) e Fronteira C-ABI (`crates/bot-ffi`) [TDD]

### Task 6: `OrtBackend` com CPU Padrão, DirectML Sob Demanda e Downgrade Automático

**Skills:** `@rust-pro`, `@ml-engineer`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-runtime-ort\Cargo.toml`
- Create: `e:\IA\crates\bot-runtime-ort\src\lib.rs`
- Create: `e:\IA\crates\bot-runtime-ort\tests\ort_backend_tests.rs`
- Create: `e:\IA\crates\bot-runtime-ort\tests\generate_fixture.py`

**Step 1: Create fixture generator (`crates/bot-runtime-ort/tests/generate_fixture.py`)**

Generates a deterministic linear-layer `test_policy.onnx` (input `obs` `[B, 4]` → outputs `logits` `[B, 3]` and optional `mean`/`log_std`) plus `test_manifest.json` with SHA-256 and reference PyTorch/ORT outputs so Rust tests can verify exact numerical parity (`atol = 1e-5`).

**Step 2: Write failing integration tests (`crates/bot-runtime-ort/tests/ort_backend_tests.rs`)**

1. `loads_manifest_and_runs_cpu_inference_with_parity`: runs `OrtBackend` with `GpuMode::Disabled`, matches reference logits within `1e-5`, reports `BackendKind::Cpu`.
2. `routes_by_batch_threshold_and_runs_directml_on_amd_gpu`: with `gpu_batch_threshold = 4`, `batch_size = 2` uses `BackendKind::Cpu`, while `batch_size = 8` uses `BackendKind::DirectMl` (when DirectML DLL is present) and matches CPU logits within `1e-4`.
3. `downgrades_to_cpu_gracefully_if_directml_unavailable`: simulates DirectML disabled/unavailable during routing and verifies inference still succeeds via `BackendKind::Cpu`.

**Step 3: Run test to verify it fails (RED)**

Run:
```powershell
cd e:\IA\python
uv run python ..\crates\bot-runtime-ort\tests\generate_fixture.py
cd e:\IA
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
cargo test -p bot-runtime-ort
```
Expected: FAIL (`bot-runtime-ort` not implemented yet). Also confirms whether `ort 2.0.0-rc.15` API version matches `e:\IA\runtime\bin\onnxruntime.dll` (if `ort` reports an API version mismatch, download the matching `Microsoft.ML.OnnxRuntime.DirectML` NuGet zip into `e:\IA\runtime\bin\` inside `scripts/sync_ort_dlls.ps1` and re-verify before proceeding).

**Step 4: Implement `crates/bot-runtime-ort/src/lib.rs`**

- `OrtConfig`: `enable_directml: bool`, `gpu_batch_threshold: usize` (default `128`, later calibrated by Task 11 benchmark), `intra_threads: usize` (default `1`), `force_cpu_on_dml_error: bool` (default `true`), `dylib_path: Option<PathBuf>`.
- `OrtBackend`:
  - Initializes `ort` environment cleanly (`load-dynamic`).
  - Always builds `Mutex<Session>` for CPU (`GraphOptimizationLevel::Level3`).
  - Optionally builds `Mutex<Session>` for `DirectMLExecutionProvider`; if creation fails and `force_cpu_on_dml_error == true`, keeps `dml_session = None` and logs fallback rather than failing load.
  - Validates ONNX input/output tensor names (`obs`, `logits`, `mean`, `log_std`) against `BotSpec`.
  - Implements `InferenceBackend::infer_batch`: routes `batch_size >= gpu_batch_threshold` to DirectML if available; on DML runtime error, disables/downgrades to CPU seamlessly.

**Step 5: Run tests to verify PASS (GREEN)**

Run:
```powershell
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
cargo test -p bot-runtime-ort
```
Expected: All 3 tests pass (`BackendKind::Cpu` and `BackendKind::DirectMl` verified on AMD RX 9060 XT).

**Step 6: Commit**

```powershell
git add scripts/sync_ort_dlls.ps1 crates/bot-runtime-ort
git commit -m "feat(bot-runtime-ort): implement ONNX Runtime backend with CPU default and DirectML routing"
```

---

### Task 7: Camada C-ABI Panic-Free (`crates/bot-ffi`) + `gamebot.h` (`cbindgen`) + `examples/c_ffi_demo`

**Skills:** `@rust-pro`, `@verification-before-completion`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-ffi\Cargo.toml`
- Create: `e:\IA\crates\bot-ffi\cbindgen.toml`
- Create: `e:\IA\crates\bot-ffi\build.rs`
- Create: `e:\IA\crates\bot-ffi\src\lib.rs`
- Create: `e:\IA\crates\bot-ffi\include\gamebot.h` (generated by `build.rs` via `cbindgen`)
- Create: `e:\IA\crates\bot-ffi\tests\ffi_safety_tests.rs`
- Create: `e:\IA\examples\c_ffi_demo\main.c`
- Create: `e:\IA\examples\c_ffi_demo\build_and_run.ps1`

**Step 1: Define C-ABI types and functions (`crates/bot-ffi/src/lib.rs`)**

- `#[repr(C)] pub enum BotStatus { Ok = 0, NullPointer = 1, InvalidUtf8 = 2, InvalidConfig = 3, InvalidManifest = 4, ChecksumMismatch = 5, DimensionMismatch = 6, RuntimeError = 7, PanicCaught = 255 }`
- `#[repr(C)] pub struct BotRuntimeConfigC`: `enable_directml: bool`, `gpu_batch_threshold: u32`, `decision_interval_ticks: u32`, `stochastic: bool`, `temperature: f32`, `seed: u64`, `inspect_level: u8` (`0=Off, 1=Summary, 2=Full`), `jsonl_log_path: *const c_char`.
- `#[repr(C)] pub struct BotDecisionSummaryC`: `agent_id: u64`, `tick: u64`, `chosen_action: i32`, `chosen_prob: f32`, `entropy: f32`, `reason_code: u8`, `backend_used: u8`, `latency_us: u32`.
- `pub type BotDecisionCallbackC = Option<extern "C" fn(*const BotDecisionSummaryC, *mut c_void)>;`
- Exported functions (`extern "C"` wrapped in `std::panic::catch_unwind`):
  - `bot_runtime_create(manifest_path: *const c_char, config: *const BotRuntimeConfigC, callback: BotDecisionCallbackC, user_data: *mut c_void, out_handle: *mut *mut BotRuntimeHandle) -> BotStatus`
  - `bot_runtime_step_batch(handle: *mut BotRuntimeHandle, tick: u64, agent_ids: *const u64, obs_ptr: *const f32, obs_len: usize, mask_ptr: *const u8, mask_len: usize, batch_size: usize, out_discrete: *mut i32, out_continuous: *mut f32, out_summaries: *mut BotDecisionSummaryC) -> BotStatus`
  - `bot_runtime_last_error(out_buf: *mut c_char, buf_len: usize) -> usize`
  - `bot_runtime_destroy(handle: *mut BotRuntimeHandle)`

**Step 2: Write failing FFI safety tests (`crates/bot-ffi/tests/ffi_safety_tests.rs`)**

Test null `manifest_path`, null `out_handle`, null `obs_ptr` with `batch_size > 0`, `batch_size == 0`, mismatched `obs_len`, and `bot_runtime_destroy(null)` — asserting exact `BotStatus` error codes without panicking.

**Step 3: Run test to verify fail (RED), then implement `bot-ffi`, `cbindgen.toml`, `build.rs`**

Run: `cargo test -p bot-ffi`
Expected: First fails (unimplemented), then passes all safety tests and generates `crates/bot-ffi/include/gamebot.h`.

**Step 4: Create `examples/c_ffi_demo/main.c` and `build_and_run.ps1`, compile with MSVC `cl.exe` and run**

`examples/c_ffi_demo/main.c` loads the test fixture manifest from Task 6, runs a 4-agent `bot_runtime_step_batch` call with an action mask, prints each agent's chosen action, `chosen_prob`, `entropy`, and callback decision log, and cleans up via `bot_runtime_destroy`.

Run:
```powershell
cargo build -p bot-ffi --release
powershell -ExecutionPolicy Bypass -File e:\IA\examples\c_ffi_demo\build_and_run.ps1
```
Expected: `cl.exe` compiles `main.c` against `gamebot.h` and `bot_ffi.dll.lib` with zero errors; executing `c_ffi_demo.exe` prints 4 agent decision summaries with probabilities summing meaningfully and exits with code 0.

**Step 5: Commit**

```powershell
git add crates/bot-ffi examples/c_ffi_demo
git commit -m "feat(bot-ffi): add panic-free C-ABI runtime, cbindgen header, and MSVC C demo"
```

---

## Fase 3 — Ponte Binária (`crates/bot-bridge`) e Pipeline RL Python (`python/gamebot_train`) [TDD]

### Task 8: Protocolo Binário Local `bot-bridge` (Rust + Cliente Vetorizado Python)

**Skills:** `@rust-pro`, `@python-pro`, `@test-driven-development`

**Files:**
- Create: `e:\IA\crates\bot-bridge\Cargo.toml`
- Create: `e:\IA\crates\bot-bridge\src\lib.rs`
- Create: `e:\IA\crates\bot-bridge\src\protocol.rs`
- Create: `e:\IA\crates\bot-bridge\src\server.rs`
- Create: `e:\IA\crates\bot-bridge\tests\bridge_tests.rs`
- Create: `e:\IA\python\gamebot_train\bridge.py`
- Create: `e:\IA\python\tests\test_bridge.py`

**Step 1: Define wire protocol (`protocol.rs`) and Rust `BridgeGameEnv` trait (`server.rs`)**

Framing over TCP `127.0.0.1:<port>`: `[u32 LE payload_len][u8 msg_tag][payload...]`:
- `0x01 HandshakeReq { protocol_version: u32 }` → `0x02 HandshakeResp { protocol_version: u32, spec_json }`
- `0x03 ResetReq { seed: u64 }` → `0x04 StepObsPayload { num_agents: u32, agent_ids: [u64], obs: [f32], masks: [u8], rewards: [f32], terminated: [u8], truncated: [u8] }`
- `0x05 StepReq { num_agents: u32, discrete_actions: [i32], continuous_actions: [f32] }` → `0x04 StepObsPayload`
- `0x06 CloseReq` → `0x07 Ack`

When `BridgeServer::serve_on_ephemeral_port` binds `127.0.0.1:0`, it prints `READY <port>` to `stdout` and flushes immediately so the Python `VectorizedBridgeEnv` can spawn N headless worker subprocesses concurrently without port collisions.

**Step 2: Write failing tests in Rust (`bridge_tests.rs`) and Python (`test_bridge.py`)**

- Rust test: round-trip `Handshake`, `Reset`, `Step`, `Close` against a trivial `BridgeGameEnv` fixture + protocol version mismatch rejection.
- Python test: spawn a lightweight echo/mock server and verify `BridgeClient` binary pack/unpack exactness for `Handshake`, `Reset`, `Step`, `Close`, and protocol version error.

**Step 3: Run tests (RED → implement → GREEN)**

Run:
```powershell
cargo test -p bot-bridge
cd e:\IA\python; uv run pytest tests/test_bridge.py -v
```
Expected: Both Rust and Python bridge test suites pass.

**Step 4: Commit**

```powershell
cd e:\IA
git add crates/bot-bridge python/gamebot_train/bridge.py python/tests/test_bridge.py
git commit -m "feat(bot-bridge): implement length-prefixed TCP training bridge in Rust and Python"
```

---

### Task 9: Trainer PPO Multiagente em PyTorch + Exportação ONNX Validada (`python/gamebot_train`)

**Skills:** `@python-pro`, `@ml-engineer`, `@test-driven-development`

**Files:**
- Create: `e:\IA\python\gamebot_train\spec.py`
- Create: `e:\IA\python\gamebot_train\networks.py`
- Create: `e:\IA\python\gamebot_train\ppo.py`
- Create: `e:\IA\python\gamebot_train\export.py`
- Create: `e:\IA\python\gamebot_train\cli.py`
- Create: `e:\IA\python\tests\test_networks_and_export.py`
- Create: `e:\IA\python\tests\test_ppo_smoke.py`

**Step 1: Write failing tests (`test_networks_and_export.py`, `test_ppo_smoke.py`)**

1. `test_actor_critic_supports_discrete_masked_continuous_and_hybrid`: verifies masked logits (`mask == 0`) get probability `0.0`, continuous outputs respect bounds, and `RunningMeanStd` updates correctly.
2. `test_export_onnx_embeds_normalization_and_passes_parity`: exports `ActorPolicyWrapper` (containing `RunningMeanStd` + actor head returning raw `logits` and/or `mean` + `log_std` with dynamic `batch` axis) to `model.onnx` + `bot_manifest.json`, verifies SHA-256 and `np.allclose(torch_out, ort_out, atol=1e-5)` for `batch = 1` and `batch = 17`.
3. `test_ppo_smoke_improves_reward_on_toy_multiagent_env`: runs short PPO training on a fast 2-agent Python toy env (reach target + masked bonus action) and verifies mean episode return increases cleanly without NaNs.

**Step 2: Run pytest to verify failure (RED)**

Run: `cd e:\IA\python; uv run pytest tests/test_networks_and_export.py tests/test_ppo_smoke.py -v`
Expected: FAIL (`spec`, `networks`, `ppo`, `export` modules missing).

**Step 3: Implement `spec.py`, `networks.py`, `ppo.py`, `export.py`, and `cli.py`**

Key requirements:
- `spec.py`: Pydantic v2 models mirroring `BotSpec` and `BotManifest` (`schema_version = 1`, `Discrete`, `MultiDiscrete`, `Continuous`, `Hybrid`, `default_safe_action`).
- `networks.py`: `RunningMeanStd` (`mean`, `var`, `count` buffers), `ActorCritic` MLP (`64x64` or configurable `hidden_sizes`, `Tanh` activations) with discrete logits head, continuous `mean` + learnable `log_std` head, and `PolicyExportWrapper` exposing only deterministic actor forward pass (normalization + network → raw `logits` / `mean` + `log_std`).
- `ppo.py`: Vectorized multi-agent rollout collector (supports `VectorizedBridgeEnv` and self-play opponent checkpoints), GAE($\lambda$), clipped PPO surrogate loss, value loss, entropy bonus, gradient clipping, and evaluation loop.
- `export.py`: `torch.onnx.export` (opset 17/18, dynamic batch axis), runs immediate `onnxruntime` CPU verification (`atol = 1e-5`), computes `sha256` of `model.onnx`, and writes `bot_manifest.json`.
- `cli.py`: `gamebot-train --worker-cmd "..." --workers 4 --total-steps 50000 --out-dir ...` entrypoint.

**Step 4: Run tests and linters (GREEN)**

Run:
```powershell
cd e:\IA\python
uv run pytest -v
uv run ruff check gamebot_train tests
uv run mypy gamebot_train
```
Expected: All pytest tests pass, `ruff check` and `mypy` report 0 errors.

**Step 5: Commit**

```powershell
cd e:\IA
git add python/gamebot_train python/tests
git commit -m "feat(gamebot-train): add multi-agent masked PPO trainer and parity-verified ONNX exporter"
```

---

## Fase 4 — Jogos-Exemplo de Validação, Benchmarks e Verificação Final

### Task 10: Jogo-Exemplo 1 (`examples/arena_2d`) — Tempo Real Multiagente (Treino → ONNX → Inferência Rust + Log JSONL)

**Skills:** `@game-development`, `@rust-pro`, `@ml-engineer`, `@verification-before-completion`

**Files:**
- Create: `e:\IA\examples\arena_2d\Cargo.toml`
- Create: `e:\IA\examples\arena_2d\src\lib.rs`
- Create: `e:\IA\examples\arena_2d\src\env.rs`
- Create: `e:\IA\examples\arena_2d\src\main.rs`
- Create: `e:\IA\examples\arena_2d\tests\arena_tests.rs`

**Step 1: Design and implement `arena_2d` game simulation (`env.rs`)**

- **World:** 20×20 continuous arena, fixed step `dt = 1/60s` (60 FPS simulation), 4 agents (2 teams of 2, or 4-bot skirmish vs scripted/random baseline opponents), pickups/objectives + ranged pulse/dash mechanic.
- **Observation (`obs_dim = 16` per bot):** own normalized `(x, y, vx, vy, hp, dash_cd, facing_cos, facing_sin)` + nearest enemy relative `(dx, dy, dist, hp)` + nearest pickup `(dx, dy)` + arena wall proximity `(wx, wy)`.
- **Action Space (`Hybrid`):** `continuous_dim = 2` (`move_x, move_y` in `[-1, 1]`) + `discrete_branches = [2]` (`0: no_dash`, `1: dash`), with `action_mask` blocking `dash` whenever `dash_cd > 0.0`.
- **CLI Modes (`main.rs`):**
  - `--mode bridge`: implements `BridgeGameEnv` and launches `BridgeServer` for Python PPO training.
  - `--mode eval --manifest <path> --episodes 30 --log-jsonl <path>`: pits 2 SDK-controlled bots (`BotRuntime` + `OrtBackend` + `DecisionInspector`) against 2 valid-random baseline bots, reporting win rate, average score, inference latency, and writing `DecisionRecord` lines to JSONL.

**Step 2: Write unit tests (`tests/arena_tests.rs`) and verify simulation invariants**

Test reset determinism by seed, dash cooldown setting `action_mask = [1, 0]`, boundary clamping, and clean episode termination.
Run: `cargo test -p arena_2d` (RED → implement → GREEN).

**Step 3: Train `arena_2d` bots via Python PPO, export ONNX, and evaluate in Rust**

Run:
```powershell
cargo build -p arena_2d --release
cd e:\IA\python
uv run gamebot-train --worker-cmd "e:\IA\target\release\arena_2d.exe --mode bridge" --workers 4 --total-steps 80000 --out-dir "e:\IA\artifacts\arena_2d" --seed 7
cd e:\IA
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
.\target\release\arena_2d.exe --mode eval --manifest "e:\IA\artifacts\arena_2d\bot_manifest.json" --episodes 30 --log-jsonl "e:\IA\artifacts\arena_2d\decisions.jsonl"
```
Expected: Training completes smoothly, exports `model.onnx` + `bot_manifest.json` with parity check passing; Rust `eval` shows trained SDK bots clearly outperform random baseline bots (e.g., > 70% win rate / higher mean score) and `decisions.jsonl` contains valid `DecisionRecord` JSON lines with `probs`, `entropy`, and `DecisionReason`.

**Step 4: Commit**

```powershell
git add examples/arena_2d
git commit -m "feat(examples): add arena_2d real-time multi-agent example and validate end-to-end RL flow"
```

---

### Task 11: Jogo-Exemplo 2 (`examples/tactical_turn`) + Benchmarks CPU vs. DirectML (`examples/bench_inference`) + Verificação Final

**Skills:** `@game-development`, `@rust-pro`, `@ml-engineer`, `@verification-before-completion`

**Files:**
- Create: `e:\IA\examples\tactical_turn\Cargo.toml`
- Create: `e:\IA\examples\tactical_turn\src\lib.rs`
- Create: `e:\IA\examples\tactical_turn\src\env.rs`
- Create: `e:\IA\examples\tactical_turn\src\main.rs`
- Create: `e:\IA\examples\tactical_turn\tests\tactical_tests.rs`
- Create: `e:\IA\examples\bench_inference\Cargo.toml`
- Create: `e:\IA\examples\bench_inference\src\main.rs`
- Create: `e:\IA\docs\benchmarks.md`

**Step 1: Design and implement `tactical_turn` (turn-based grid duel with strict dynamic action masking)**

- **World:** 5×5 tactical grid with obstacles, 2 units (Player/Bot vs Opponent), HP, AP, and skill cooldown.
- **Observation (`obs_dim = 20`):** normalized coordinates, relative target vector, HP ratios, cooldown, obstacle adjacency flags, turn counter.
- **Action Space (`Discrete(9)`):** `0: Wait`, `1..=4: Move N/S/E/W`, `5: MeleeAttack` (adj only), `6: RangedShot` (range <= 3 & cooldown == 0), `7: Guard`, `8: Heal` (HP < max & cooldown == 0). Dynamic `action_mask` strictly enforces all grid bounds, obstacle collisions, range, and cooldowns every turn.
- **CLI Modes:** `--mode bridge` (supports self-play / vs valid random opponent) and `--mode eval --manifest <path> --episodes 100 --log-jsonl <path>`.

**Step 2: Write unit tests (`tests/tactical_tests.rs`), train via PPO, and evaluate in Rust**

Run:
```powershell
cargo test -p tactical_turn
cargo build -p tactical_turn --release
cd e:\IA\python
uv run gamebot-train --worker-cmd "e:\IA\target\release\tactical_turn.exe --mode bridge" --workers 4 --total-steps 80000 --self-play --out-dir "e:\IA\artifacts\tactical_turn" --seed 11
cd e:\IA
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
.\target\release\tactical_turn.exe --mode eval --manifest "e:\IA\artifacts\tactical_turn\bot_manifest.json" --episodes 100 --log-jsonl "e:\IA\artifacts\tactical_turn\decisions.jsonl"
```
Expected: Trained bot never selects a masked illegal action, wins decisively (> 75% win rate) against the valid-random tactical baseline, and produces full per-turn probability distribution logs in `decisions.jsonl`.

**Step 3: Build & run `examples/bench_inference` (CPU vs. DirectML on AMD RX 9060 XT) and record `docs/benchmarks.md`**

Measure warmup + 200 timed iterations across `batch_size = 1, 16, 64, 128, 512, 1024` for both `BackendKind::Cpu` and `BackendKind::DirectMl` using the exported `arena_2d` ONNX policy (and a larger stress MLP variant, e.g., `256x256` to observe GPU crossover clearly). Record exact p50 / p95 latencies (in microseconds) and update the default `gpu_batch_threshold` recommendation in `docs/benchmarks.md`.

Run:
```powershell
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
cargo run -p bench_inference --release -- --manifest "e:\IA\artifacts\arena_2d\bot_manifest.json"
```
Expected: CPU latency for `batch = 64` (50–100 bots range) is well under `< 2000 us` (2 ms); DirectML executes cleanly on AMD Radeon RX 9060 XT without errors, and measured crossover threshold is documented in `e:\IA\docs\benchmarks.md`.

**Step 4: Full Verification Gate (`@verification-before-completion`)**

Run the entire workspace verification suite after all edits:
```powershell
cd e:\IA
$env:ORT_DYLIB_PATH = "e:\IA\runtime\bin\onnxruntime.dll"
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
powershell -ExecutionPolicy Bypass -File e:\IA\examples\c_ffi_demo\build_and_run.ps1
cd e:\IA\python
uv run pytest -v
uv run ruff check gamebot_train tests
uv run mypy gamebot_train
```
Expected: Zero test failures, zero clippy warnings, zero ruff/mypy errors, `c_ffi_demo.exe` exits 0, and both example games verified against random baselines.

**Step 5: Final Commit**

```powershell
cd e:\IA
git add examples/tactical_turn examples/bench_inference docs/benchmarks.md
git commit -m "feat(examples): add tactical_turn example, CPU/DirectML benchmarks, and full verification"
```
