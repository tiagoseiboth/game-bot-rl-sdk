use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bot_core::backend::{InferenceBackend, RawPolicyOutput};
use bot_core::error::CoreError;
use bot_core::inspector::{
    BackendKind, DecisionReason, FallbackCause, InspectLevel, InspectorConfig, PolicyMode,
};
use bot_core::runtime::{AgentAction, BotRuntime, BotRuntimeConfig};
use bot_core::spec::{ActionSpec, BotSpec, DefaultSafeAction};

struct StubBackend {
    calls: AtomicUsize,
    last_batch_size: AtomicUsize,
    fail_with_error: bool,
}

impl StubBackend {
    fn new(fail_with_error: bool) -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            last_batch_size: AtomicUsize::new(0),
            fail_with_error,
        })
    }
}

impl InferenceBackend for StubBackend {
    fn infer_batch(&self, obs_flat: &[f32], batch_size: usize) -> Result<RawPolicyOutput, CoreError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.last_batch_size.store(batch_size, Ordering::SeqCst);
        if self.fail_with_error {
            return Err(CoreError::BackendFailure("simulated gpu/cpu fault".into()));
        }
        assert!(obs_flat.iter().all(|v| v.is_finite()), "backend received non-finite obs");
        let obs_dim = obs_flat.len() / batch_size.max(1);
        let mut logits = Vec::with_capacity(batch_size * 3);
        for b in 0..batch_size {
            let signal = obs_flat[b * obs_dim];
            // If signal > 0 prefer action 2, else prefer action 1
            if signal > 0.0 {
                logits.extend_from_slice(&[0.0, 1.0, 3.0]);
            } else {
                logits.extend_from_slice(&[0.0, 3.0, 1.0]);
            }
        }
        Ok(RawPolicyOutput {
            logits,
            mean: vec![],
            log_std: vec![],
            backend_used: BackendKind::Stub,
        })
    }
}

struct ArcBackend(Arc<StubBackend>);

impl InferenceBackend for ArcBackend {
    fn infer_batch(&self, obs_flat: &[f32], batch_size: usize) -> Result<RawPolicyOutput, CoreError> {
        self.0.infer_batch(obs_flat, batch_size)
    }
}

fn discrete_spec() -> BotSpec {
    BotSpec {
        obs_dim: 2,
        action_spec: ActionSpec::Discrete { n: 3 },
        action_labels: vec!["wait".into(), "move".into(), "attack".into()],
        default_safe_action: DefaultSafeAction {
            discrete: vec![0],
            continuous: vec![],
        },
    }
}

#[test]
fn batches_multiple_agents_in_single_backend_call() {
    let stub = StubBackend::new(false);
    let mut rt = BotRuntime::new(
        discrete_spec(),
        Box::new(ArcBackend(Arc::clone(&stub))),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: 1,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig {
                level: InspectLevel::Summary,
                ..Default::default()
            },
        },
        None,
    )
    .unwrap();

    let agents = [10u64, 20, 30, 40];
    let obs = [
        1.0f32, 0.0, // wants action 2
        -1.0, 0.0,   // wants action 1
        1.0, 0.0,    // wants action 2 (masked out -> picks action 1)
        -1.0, 0.0,   // wants action 1
    ];
    let masks = [
        1u8, 1, 1,
        1, 1, 1,
        1, 1, 0,
        1, 1, 1,
    ];
    let mut out = Vec::new();
    rt.step_batch(0, &agents, &obs, Some(&masks), &mut out).unwrap();

    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);
    assert_eq!(stub.last_batch_size.load(Ordering::SeqCst), 4);
    assert_eq!(out.len(), 4);
    assert_eq!(out[0].discrete, vec![2]);
    assert_eq!(out[1].discrete, vec![1]);
    assert_eq!(out[2].discrete, vec![1]);
    assert_eq!(out[3].discrete, vec![1]);
    assert_eq!(rt.inspector().recent().len(), 4);
}

#[test]
fn decision_interval_ticks_reuses_last_action_between_ticks() {
    let stub = StubBackend::new(false);
    let mut rt = BotRuntime::new(
        discrete_spec(),
        Box::new(ArcBackend(Arc::clone(&stub))),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: 1,
            decision_interval_ticks: 3,
            inspector_config: InspectorConfig {
                level: InspectLevel::Summary,
                ..Default::default()
            },
        },
        None,
    )
    .unwrap();

    let agents = [1u64, 2];
    let obs = [1.0f32, 0.0, -1.0, 0.0];
    let masks = [1u8, 1, 1, 1, 1, 1];
    let mut out: Vec<AgentAction> = Vec::new();

    rt.step_batch(0, &agents, &obs, Some(&masks), &mut out).unwrap();
    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);
    assert_eq!(out[0].reason, DecisionReason::GreedyMaxProb);

    rt.step_batch(1, &agents, &obs, Some(&masks), &mut out).unwrap();
    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);
    assert_eq!(out[0].discrete, vec![2]);
    assert_eq!(out[0].reason, DecisionReason::ReusedBetweenDecisionTicks);

    rt.step_batch(2, &agents, &obs, Some(&masks), &mut out).unwrap();
    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);

    rt.step_batch(3, &agents, &obs, Some(&masks), &mut out).unwrap();
    assert_eq!(stub.calls.load(Ordering::SeqCst), 2);
    assert_eq!(out[0].reason, DecisionReason::GreedyMaxProb);
}

#[test]
fn invalidated_cached_action_under_new_mask_reinferred_safely() {
    let stub = StubBackend::new(false);
    let mut rt = BotRuntime::new(
        discrete_spec(),
        Box::new(ArcBackend(Arc::clone(&stub))),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: 1,
            decision_interval_ticks: 4,
            inspector_config: InspectorConfig::default(),
        },
        None,
    )
    .unwrap();

    let agents = [7u64];
    let obs = [1.0f32, 0.0];
    let mut out = Vec::new();

    rt.step_batch(0, &agents, &obs, Some(&[1, 1, 1]), &mut out).unwrap();
    assert_eq!(out[0].discrete, vec![2]);
    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);

    // On tick 1, action 2 becomes illegal! Runtime must not emit illegal cached action 2.
    rt.step_batch(1, &agents, &obs, Some(&[1, 1, 0]), &mut out).unwrap();
    assert_eq!(out[0].discrete, vec![1]);
    assert_eq!(stub.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn obs_nan_isolated_to_corrupted_agent_without_poisoning_batch() {
    let stub = StubBackend::new(false);
    let mut rt = BotRuntime::new(
        discrete_spec(),
        Box::new(ArcBackend(Arc::clone(&stub))),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: 5,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig {
                level: InspectLevel::Summary,
                ..Default::default()
            },
        },
        None,
    )
    .unwrap();

    let agents = [1u64, 2, 3];
    let obs = [
        1.0f32, 0.0,
        f32::NAN, 0.0,
        -1.0, 0.0,
    ];
    let mut out = Vec::new();
    rt.step_batch(0, &agents, &obs, None, &mut out).unwrap();

    assert_eq!(stub.calls.load(Ordering::SeqCst), 1);
    assert_eq!(stub.last_batch_size.load(Ordering::SeqCst), 2);
    assert_eq!(out[0].discrete, vec![2]);
    assert_eq!(out[0].reason, DecisionReason::GreedyMaxProb);
    assert_eq!(out[1].discrete, vec![0]);
    assert_eq!(out[1].reason, DecisionReason::Fallback(FallbackCause::InvalidFloat));
    assert_eq!(out[2].discrete, vec![1]);
}

#[test]
fn backend_error_falls_back_gracefully_and_dimension_mismatch_returns_err() {
    let stub = StubBackend::new(true);
    let mut rt = BotRuntime::new(
        discrete_spec(),
        Box::new(ArcBackend(Arc::clone(&stub))),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: 1,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig {
                level: InspectLevel::Summary,
                ..Default::default()
            },
        },
        None,
    )
    .unwrap();

    let mut out = Vec::new();
    let bad_err = rt.step_batch(0, &[1, 2], &[0.0, 0.0], None, &mut out).unwrap_err();
    assert!(matches!(bad_err, CoreError::DimensionMismatch { .. }));

    rt.step_batch(0, &[1, 2], &[0.0, 0.0, 0.0, 0.0], None, &mut out).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].discrete, vec![0]);
    assert_eq!(out[0].reason, DecisionReason::Fallback(FallbackCause::BackendError));
    assert_eq!(rt.inspector().recent().len(), 2);
}
