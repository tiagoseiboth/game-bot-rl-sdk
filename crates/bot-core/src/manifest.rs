use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::CoreError;
use crate::spec::BotSpec;

/// Supported manifest schema version for v1.
pub const CURRENT_SCHEMA_VERSION: u32 = 1;

/// Versioned model manifest paired with an exported ONNX policy file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BotManifest {
    pub schema_version: u32,
    pub model_file: String,
    pub model_sha256: String,
    pub spec: BotSpec,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// Computes lowercase hex-encoded SHA-256 digest of raw bytes.
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn validate_safe_relative_model_path(model_file: &str) -> Result<PathBuf, CoreError> {
    if model_file.trim().is_empty() {
        return Err(CoreError::InvalidManifest(
            "model_file must not be empty".into(),
        ));
    }
    let rel = Path::new(model_file);
    if rel.is_absolute() {
        return Err(CoreError::InvalidManifest(format!(
            "model_file must be relative, got '{model_file}'"
        )));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(CoreError::InvalidManifest(format!(
                    "model_file contains unsafe path component: '{model_file}'"
                )));
            }
        }
    }
    Ok(rel.to_path_buf())
}

impl BotManifest {
    /// Parses a manifest JSON string and verifies schema, spec, path safety, and ONNX SHA-256.
    pub fn from_json_and_verify(json_str: &str, model_bytes: &[u8]) -> Result<Self, CoreError> {
        let manifest: Self = serde_json::from_str(json_str)
            .map_err(|err| CoreError::InvalidManifest(err.to_string()))?;

        if manifest.schema_version != CURRENT_SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion(manifest.schema_version));
        }

        validate_safe_relative_model_path(&manifest.model_file)?;
        manifest.spec.validate()?;

        let expected = manifest.model_sha256.trim().to_ascii_lowercase();
        let actual = compute_sha256_hex(model_bytes);
        if expected != actual {
            return Err(CoreError::ChecksumMismatch { expected, actual });
        }

        Ok(manifest)
    }

    /// Loads `bot_manifest.json` from disk, reads the referenced ONNX file, and verifies integrity.
    pub fn load_from_path(manifest_path: &Path) -> Result<(Self, PathBuf), CoreError> {
        let json_str = fs::read_to_string(manifest_path)?;
        let parsed: Self = serde_json::from_str(&json_str)
            .map_err(|err| CoreError::InvalidManifest(err.to_string()))?;

        let rel_model = validate_safe_relative_model_path(&parsed.model_file)?;
        let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        let model_path = base_dir.join(rel_model);
        let model_bytes = fs::read(&model_path)?;

        let verified = Self::from_json_and_verify(&json_str, &model_bytes)?;
        Ok((verified, model_path))
    }
}
