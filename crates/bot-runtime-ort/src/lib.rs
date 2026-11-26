use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use bot_core::{
    BackendKind, BotManifest, BotSpec, CoreError, InferenceBackend, RawPolicyOutput,
};
use ndarray::ArrayView2;
use ort::ep::DirectML;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Configuration for [`OrtBackend`].
#[derive(Debug, Clone)]
pub struct OrtConfig {
    /// Whether to initialize a DirectML session for GPU inference when available.
    pub enable_directml: bool,
    /// Minimum batch size routed to DirectML instead of CPU.
    pub gpu_batch_threshold: usize,
    /// DirectX 12 adapter index passed to DirectML.
    pub directml_device_id: i32,
    /// Number of intra-op CPU threads for the CPU execution provider.
    pub intra_threads: usize,
    /// Automatically fall back to CPU if DirectML initialization or execution fails.
    pub force_cpu_on_dml_error: bool,
    /// Optional explicit path to `onnxruntime.dll` (or shared library on other OSes).
    pub dylib_path: Option<PathBuf>,
}

impl Default for OrtConfig {
    fn default() -> Self {
        Self {
            enable_directml: true,
            gpu_batch_threshold: 128,
            directml_device_id: 0,
            intra_threads: 1,
            force_cpu_on_dml_error: true,
            dylib_path: None,
        }
    }
}

fn resolve_dylib_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    if let Some(env_val) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_val);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("onnxruntime.dll");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    let workspace_candidate = PathBuf::from(r"e:\IA\runtime\bin\onnxruntime.dll");
    if workspace_candidate.exists() {
        return Some(workspace_candidate);
    }
    None
}

fn get_or_init_env(explicit_dylib: Option<&Path>) -> Result<Environment, CoreError> {
    let res = ORT_ENV.get_or_init(|| {
        let builder = if let Some(path) = resolve_dylib_path(explicit_dylib) {
            ort::init_from(&path)
                .map_err(|e| format!("failed to load onnxruntime from {}: {e}", path.display()))?
        } else {
            ort::init()
        };
        builder
            .with_name("gamebot_ort")
            .build()
            .map_err(|e| format!("failed to initialize ORT environment: {e}"))
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(CoreError::BackendFailure(msg.clone())),
    }
}

fn validate_session_io(session: &Session, spec: &BotSpec) -> Result<(), CoreError> {
    let has_obs = session.inputs().iter().any(|i| i.name() == "obs");
    if !has_obs {
        return Err(CoreError::InvalidManifest(
            "ONNX model must declare an input named 'obs'".into(),
        ));
    }

    let output_names: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
    if spec.total_discrete_logits() > 0 && !output_names.contains(&"logits") {
        return Err(CoreError::InvalidManifest(
            "ONNX model for discrete/hybrid spec must declare output 'logits'".into(),
        ));
    }
    if spec.continuous_dim() > 0
        && (!output_names.contains(&"mean") || !output_names.contains(&"log_std"))
    {
        return Err(CoreError::InvalidManifest(
            "ONNX model for continuous/hybrid spec must declare outputs 'mean' and 'log_std'".into(),
        ));
    }
    Ok(())
}

/// ONNX Runtime inference backend supporting CPU by default and Windows DirectML on demand.
pub struct OrtBackend {
    spec: BotSpec,
    config: OrtConfig,
    cpu_session: Mutex<Session>,
    dml_session: Mutex<Option<Session>>,
    dml_degraded: AtomicBool,
}

impl OrtBackend {
    /// Loads and SHA-256-verifies a `bot_manifest.json` + `.onnx` model pair, creating CPU and optional DirectML sessions.
    pub fn from_manifest_path(
        manifest_path: &Path,
        config: OrtConfig,
    ) -> Result<(Self, BotManifest), CoreError> {
        let (manifest, model_path) = BotManifest::load_from_path(manifest_path)?;
        let env = get_or_init_env(config.dylib_path.as_deref())?;

        let cpu_session = (|| -> ort::Result<Session> {
            Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(config.intra_threads.max(1))?
                .commit_from_file(&model_path)
        })()
        .map_err(|e| CoreError::BackendFailure(format!("CPU ORT session creation failed: {e}")))?;

        validate_session_io(&cpu_session, &manifest.spec)?;

        let mut dml_session = None;
        let mut dml_degraded = false;

        if config.enable_directml {
            let dml_ep = DirectML::default()
                .with_device_id(config.directml_device_id)
                .build()
                .error_on_failure();

            let dml_res = (|| -> ort::Result<Session> {
                Session::builder(&env)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?
                    .with_memory_pattern(false)?
                    .with_parallel_execution(false)?
                    .with_execution_providers([dml_ep])?
                    .commit_from_file(&model_path)
            })();

            match dml_res {
                Ok(sess) => {
                    dml_session = Some(sess);
                }
                Err(err) => {
                    if config.force_cpu_on_dml_error {
                        dml_degraded = true;
                    } else {
                        return Err(CoreError::BackendFailure(format!(
                            "DirectML ORT session creation failed: {err}"
                        )));
                    }
                }
            }
        }

        let backend = Self {
            spec: manifest.spec.clone(),
            config,
            cpu_session: Mutex::new(cpu_session),
            dml_session: Mutex::new(dml_session),
            dml_degraded: AtomicBool::new(dml_degraded),
        };
        Ok((backend, manifest))
    }

    pub fn has_directml(&self) -> bool {
        self.dml_session
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn is_directml_degraded(&self) -> bool {
        self.dml_degraded.load(Ordering::Acquire)
    }

    fn run_on_session(
        &self,
        session: &mut Session,
        obs_flat: &[f32],
        batch_size: usize,
        backend_used: BackendKind,
    ) -> Result<RawPolicyOutput, CoreError> {
        let obs_view = ArrayView2::from_shape((batch_size, self.spec.obs_dim), obs_flat)
            .map_err(|e| CoreError::BackendFailure(format!("invalid observation shape: {e}")))?;
        let input_ref = TensorRef::from_array_view(obs_view)
            .map_err(|e| CoreError::BackendFailure(format!("tensor ref error: {e}")))?;

        let outputs = session
            .run(ort::inputs!["obs" => input_ref])
            .map_err(|e| CoreError::BackendFailure(format!("ORT run failed: {e}")))?;

        let logits = if self.spec.total_discrete_logits() > 0 {
            let (_, data) = outputs["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| CoreError::BackendFailure(format!("extract 'logits' failed: {e}")))?;
            data.to_vec()
        } else {
            Vec::new()
        };

        let (mean, log_std) = if self.spec.continuous_dim() > 0 {
            let (_, mean_data) = outputs["mean"]
                .try_extract_tensor::<f32>()
                .map_err(|e| CoreError::BackendFailure(format!("extract 'mean' failed: {e}")))?;
            let (_, log_std_data) = outputs["log_std"]
                .try_extract_tensor::<f32>()
                .map_err(|e| {
                    CoreError::BackendFailure(format!("extract 'log_std' failed: {e}"))
                })?;
            (mean_data.to_vec(), log_std_data.to_vec())
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(RawPolicyOutput {
            logits,
            mean,
            log_std,
            backend_used,
        })
    }
}

impl InferenceBackend for OrtBackend {
    fn infer_batch(&self, obs_flat: &[f32], batch_size: usize) -> Result<RawPolicyOutput, CoreError> {
        let expected = batch_size * self.spec.obs_dim;
        if obs_flat.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: obs_flat.len(),
            });
        }

        let try_dml = self.config.enable_directml
            && batch_size >= self.config.gpu_batch_threshold
            && !self.dml_degraded.load(Ordering::Acquire);

        if try_dml {
            let mut dml_guard = self
                .dml_session
                .lock()
                .map_err(|_| CoreError::BackendFailure("DirectML session mutex poisoned".into()))?;
            if let Some(dml_sess) = dml_guard.as_mut() {
                match self.run_on_session(dml_sess, obs_flat, batch_size, BackendKind::DirectMl) {
                    Ok(out) => return Ok(out),
                    Err(err) => {
                        if self.config.force_cpu_on_dml_error {
                            *dml_guard = None;
                            self.dml_degraded.store(true, Ordering::Release);
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
        }

        let mut cpu_guard = self
            .cpu_session
            .lock()
            .map_err(|_| CoreError::BackendFailure("CPU session mutex poisoned".into()))?;
        self.run_on_session(&mut cpu_guard, obs_flat, batch_size, BackendKind::Cpu)
    }
}
