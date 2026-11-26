use crate::error::CoreError;
use crate::inspector::BackendKind;

/// Raw, unmasked policy tensors returned by an [`InferenceBackend`] for a batch of agents.
#[derive(Debug, Clone)]
pub struct RawPolicyOutput {
    /// Flat row-major discrete logits `[batch_size * total_discrete_logits]`.
    pub logits: Vec<f32>,
    /// Flat row-major continuous action means `[batch_size * continuous_dim]`.
    pub mean: Vec<f32>,
    /// Flat row-major continuous action log-stds `[batch_size * continuous_dim]`.
    pub log_std: Vec<f32>,
    /// Execution provider that produced this output.
    pub backend_used: BackendKind,
}

/// Abstract neural policy inference backend (e.g., ONNX Runtime CPU/DirectML or test stub).
pub trait InferenceBackend: Send + Sync {
    /// Runs a batched forward pass on `obs_flat` containing `batch_size * obs_dim` floats.
    fn infer_batch(&self, obs_flat: &[f32], batch_size: usize) -> Result<RawPolicyOutput, CoreError>;
}
