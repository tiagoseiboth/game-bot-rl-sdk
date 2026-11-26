use std::path::PathBuf;

use bot_core::{
    BackendKind, BotRuntime, BotRuntimeConfig, InferenceBackend, InspectLevel, InspectorConfig,
    PolicyMode,
};
use bot_runtime_ort::{OrtBackend, OrtConfig};
use serde::Deserialize;

#[derive(Deserialize)]
struct DiscreteRef {
    obs_b2: Vec<f32>,
    logits_b2: Vec<f32>,
    obs_b8: Vec<f32>,
    logits_b8: Vec<f32>,
}

#[derive(Deserialize)]
struct HybridRef {
    obs_b3: Vec<f32>,
    logits_b3: Vec<f32>,
    mean_b3: Vec<f32>,
    log_std_b3: Vec<f32>,
}

fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("test_fixtures")
        .join("ort")
        .join(name)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn loads_discrete_manifest_and_matches_pytorch_cpu_parity() {
    let dir = fixture_dir("discrete");
    let ref_data: DiscreteRef =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();

    let (backend, manifest) = OrtBackend::from_manifest_path(
        &dir.join("bot_manifest.json"),
        OrtConfig {
            enable_directml: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(manifest.spec.obs_dim, 4);
    assert!(!backend.has_directml());

    let out = backend.infer_batch(&ref_data.obs_b2, 2).unwrap();
    assert_eq!(out.backend_used, BackendKind::Cpu);
    let diff = max_abs_diff(&out.logits, &ref_data.logits_b2);
    assert!(diff < 1e-5, "CPU parity diff too large: {diff}");
}

#[test]
fn routes_by_batch_threshold_cpu_and_directml_with_parity() {
    let dir = fixture_dir("discrete");
    let ref_data: DiscreteRef =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();

    let (backend, _) = OrtBackend::from_manifest_path(
        &dir.join("bot_manifest.json"),
        OrtConfig {
            enable_directml: true,
            gpu_batch_threshold: 4,
            directml_device_id: 0,
            force_cpu_on_dml_error: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        backend.has_directml(),
        "DirectML session should be active on AMD RX 9060 XT"
    );

    let out_small = backend.infer_batch(&ref_data.obs_b2, 2).unwrap();
    assert_eq!(out_small.backend_used, BackendKind::Cpu);
    assert!(max_abs_diff(&out_small.logits, &ref_data.logits_b2) < 1e-5);

    let out_gpu = backend.infer_batch(&ref_data.obs_b8, 8).unwrap();
    assert_eq!(out_gpu.backend_used, BackendKind::DirectMl);
    let gpu_diff = max_abs_diff(&out_gpu.logits, &ref_data.logits_b8);
    assert!(gpu_diff < 1e-4, "DirectML parity diff too large: {gpu_diff}");
}

#[test]
fn runs_hybrid_model_through_bot_runtime_with_probability_inspector() {
    let dir = fixture_dir("hybrid");
    let ref_data: HybridRef =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();

    let (backend, manifest) = OrtBackend::from_manifest_path(
        &dir.join("bot_manifest.json"),
        OrtConfig {
            enable_directml: false,
            ..Default::default()
        },
    )
    .unwrap();

    let raw = backend.infer_batch(&ref_data.obs_b3, 3).unwrap();
    assert!(max_abs_diff(&raw.logits, &ref_data.logits_b3) < 1e-5);
    assert!(max_abs_diff(&raw.mean, &ref_data.mean_b3) < 1e-5);
    assert!(max_abs_diff(&raw.log_std, &ref_data.log_std_b3) < 1e-5);

    let mut runtime = BotRuntime::new(
        manifest.spec,
        Box::new(backend),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Stochastic { temperature: 1.0 },
            seed: 42,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig {
                level: InspectLevel::FullDistribution,
                ..Default::default()
            },
        },
        None,
    )
    .unwrap();

    let agents = [101u64, 102, 103];
    let masks = [1u8, 1, 1, 0, 0, 1];
    let mut out = Vec::new();
    runtime
        .step_batch(0, &agents, &ref_data.obs_b3, Some(&masks), &mut out)
        .unwrap();

    assert_eq!(out.len(), 3);
    assert_eq!(out[1].discrete, vec![0]); // action 1 masked out
    assert_eq!(out[2].discrete, vec![1]); // action 0 masked out
    for act in &out {
        assert_eq!(act.continuous.len(), 2);
        assert!(act.continuous.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }
    assert_eq!(runtime.inspector().recent().len(), 3);
    assert!(runtime.inspector().recent()[0].continuous.is_some());
}

#[test]
fn downgrades_to_cpu_gracefully_when_directml_device_fails() {
    let dir = fixture_dir("discrete");
    let ref_data: DiscreteRef =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();

    let (backend, _) = OrtBackend::from_manifest_path(
        &dir.join("bot_manifest.json"),
        OrtConfig {
            enable_directml: true,
            gpu_batch_threshold: 1,
            directml_device_id: 99,
            force_cpu_on_dml_error: true,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!backend.has_directml());
    assert!(backend.is_directml_degraded());

    let out = backend.infer_batch(&ref_data.obs_b2, 2).unwrap();
    assert_eq!(out.backend_used, BackendKind::Cpu);
    assert!(max_abs_diff(&out.logits, &ref_data.logits_b2) < 1e-5);
}
