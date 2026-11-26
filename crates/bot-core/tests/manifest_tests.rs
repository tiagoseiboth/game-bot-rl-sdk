use std::fs;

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
    assert!(matches!(
        spec_bad_bounds.validate(),
        Err(CoreError::InvalidSpec(_))
    ));

    let spec_bad_safe = BotSpec {
        obs_dim: 4,
        action_spec: ActionSpec::Discrete { n: 3 },
        action_labels: vec!["a".into(), "b".into(), "c".into()],
        default_safe_action: DefaultSafeAction {
            discrete: vec![5],
            continuous: vec![],
        },
    };
    assert!(matches!(
        spec_bad_safe.validate(),
        Err(CoreError::InvalidSpec(_))
    ));
}

#[test]
fn rejects_path_traversal_in_model_file() {
    let model_bytes = b"fake-onnx";
    let digest = sha256_hex(model_bytes);
    let json = format!(
        r#"{{
            "schema_version": {CURRENT_SCHEMA_VERSION},
            "model_file": "../evil.onnx",
            "model_sha256": "{digest}",
            "spec": {{
                "obs_dim": 4,
                "action_spec": {{ "kind": "Discrete", "n": 2 }},
                "action_labels": ["wait", "act"],
                "default_safe_action": {{ "discrete": [0], "continuous": [] }}
            }}
        }}"#
    );
    let err = BotManifest::from_json_and_verify(&json, model_bytes).unwrap_err();
    assert!(matches!(err, CoreError::InvalidManifest(_)));
}

#[test]
fn loads_valid_hybrid_manifest_and_computes_mask_size() {
    let model_bytes = b"valid-onnx-payload";
    let digest = sha256_hex(model_bytes);
    let json = format!(
        r#"{{
            "schema_version": {CURRENT_SCHEMA_VERSION},
            "model_file": "model.onnx",
            "model_sha256": "{}",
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
        }}"#,
        digest.to_uppercase()
    );
    let manifest = BotManifest::from_json_and_verify(&json, model_bytes).unwrap();
    assert_eq!(manifest.spec.action_mask_size(), 2);
    assert_eq!(manifest.spec.total_discrete_logits(), 2);
    assert_eq!(manifest.spec.continuous_dim(), 2);

    // Also verify BotManifest::load_from_path on disk
    let dir = std::env::temp_dir().join(format!("bot_core_manifest_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("model.onnx");
    let manifest_path = dir.join("bot_manifest.json");
    fs::write(&model_path, model_bytes).unwrap();
    fs::write(&manifest_path, &json).unwrap();

    let (loaded, resolved_model_path) = BotManifest::load_from_path(&manifest_path).unwrap();
    assert_eq!(loaded.spec, manifest.spec);
    assert_eq!(resolved_model_path, model_path);

    let _ = fs::remove_dir_all(&dir);
}
