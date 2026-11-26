use thiserror::Error;

/// Errors produced by `bot-core` contract validation, manifest loading, and runtime execution.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("unsupported manifest schema version: {0}")]
    UnsupportedSchemaVersion(u32),

    #[error("invalid manifest: {0}")]
    InvalidManifest(String),

    #[error("invalid bot specification: {0}")]
    InvalidSpec(String),

    #[error("model checksum mismatch (expected {expected}, got {actual})")]
    ChecksumMismatch { expected: String, actual: String },

    #[error("dimension mismatch (expected {expected}, got {actual})")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("inference backend failure: {0}")]
    BackendFailure(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
