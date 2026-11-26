use std::fs;
use std::sync::{Arc, Mutex};

use bot_core::inspector::{
    BackendKind, DecisionInspector, DecisionReason, DecisionRecord, FallbackCause, InspectLevel,
    InspectorConfig, PolicyMode,
};
use bot_core::policy::{masked_softmax, sample_continuous, select_discrete_branch};
use bot_core::spec::{ActionSpec, BotSpec, DefaultSafeAction};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn make_discrete_spec() -> BotSpec {
    BotSpec {
        obs_dim: 4,
        action_spec: ActionSpec::Discrete { n: 3 },
        action_labels: vec!["idle".into(), "dodge".into(), "attack".into()],
        default_safe_action: DefaultSafeAction {
            discrete: vec![0],
            continuous: vec![],
        },
    }
}

#[test]
fn masked_softmax_ignores_blocked_actions_and_handles_large_logits() {
    let probs = masked_softmax(&[10000.0, 10001.0, 10002.0], Some(&[1, 0, 1]), 1.0).unwrap();
    assert_eq!(probs.len(), 3);
    assert_eq!(probs[1], 0.0);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    assert!(probs[2] > probs[0]);
}

#[test]
fn all_zero_mask_triggers_safe_action_and_logs_fallback() {
    let spec = make_discrete_spec();
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let (action, reason, branch_rec) = select_discrete_branch(
        &spec,
        0,
        &[1.0, 2.0, 3.0],
        Some(&[0, 0, 0]),
        PolicyMode::Greedy,
        &mut rng,
        InspectLevel::FullDistribution,
        3,
    );
    assert_eq!(action, 0);
    assert_eq!(
        reason,
        DecisionReason::Fallback(FallbackCause::AllActionsMasked)
    );
    let rec = branch_rec.unwrap();
    assert_eq!(rec.chosen_action, 0);
    assert_eq!(rec.chosen_prob, 0.0);
    assert_eq!(rec.probs.unwrap(), vec![0.0, 0.0, 0.0]);
}

#[test]
fn nan_or_inf_in_logits_triggers_safe_fallback() {
    let spec = make_discrete_spec();
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let (action, reason, _) = select_discrete_branch(
        &spec,
        0,
        &[1.0, f32::NAN, 3.0],
        Some(&[1, 1, 1]),
        PolicyMode::Stochastic { temperature: 1.0 },
        &mut rng,
        InspectLevel::Summary,
        3,
    );
    assert_eq!(action, 0);
    assert_eq!(
        reason,
        DecisionReason::Fallback(FallbackCause::InvalidFloat)
    );
}

#[test]
fn stochastic_sampling_is_deterministic_given_same_seed() {
    let spec = make_discrete_spec();
    let logits = [0.2, 0.8, 0.5];
    let run = |seed: u64| -> Vec<(i32, DecisionReason)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..12)
            .map(|_| {
                let (act, reason, _) = select_discrete_branch(
                    &spec,
                    0,
                    &logits,
                    Some(&[1, 1, 1]),
                    PolicyMode::Stochastic { temperature: 1.0 },
                    &mut rng,
                    InspectLevel::Off,
                    3,
                );
                (act, reason)
            })
            .collect()
    };

    let run_a = run(42);
    let run_b = run(42);
    assert_eq!(run_a, run_b);
    assert!(run_a
        .iter()
        .all(|(_, r)| *r == DecisionReason::SampledByProbability));
}

#[test]
fn inspector_records_top_k_labels_entropy_and_writes_jsonl() {
    let spec = make_discrete_spec();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let (_, reason, branch_rec) = select_discrete_branch(
        &spec,
        0,
        &[0.1, 0.5, 2.0],
        Some(&[1, 1, 1]),
        PolicyMode::Greedy,
        &mut rng,
        InspectLevel::FullDistribution,
        2,
    );
    let branch_rec = branch_rec.unwrap();
    assert_eq!(branch_rec.chosen_action, 2);
    assert_eq!(branch_rec.chosen_label.as_deref(), Some("attack"));
    assert!(branch_rec.entropy > 0.0);
    assert_eq!(branch_rec.top_k.len(), 2);
    assert_eq!(branch_rec.top_k[0].label.as_deref(), Some("attack"));
    assert!(branch_rec.top_k[0].prob >= branch_rec.top_k[1].prob);

    let tmp_jsonl = std::env::temp_dir().join(format!("bot_core_log_{}.jsonl", std::process::id()));
    let _ = fs::remove_file(&tmp_jsonl);

    let callback_hits = Arc::new(Mutex::new(0usize));
    let cb_clone = Arc::clone(&callback_hits);
    let cfg = InspectorConfig {
        level: InspectLevel::FullDistribution,
        ring_capacity: 2,
        top_k: 2,
        jsonl_path: Some(tmp_jsonl.clone()),
        agent_filter: None,
        tick_stride: 1,
    };
    let mut inspector = DecisionInspector::new(
        cfg,
        Some(Arc::new(move |_rec| {
            *cb_clone.lock().unwrap() += 1;
        })),
    )
    .unwrap();

    for tick in 0..3u64 {
        inspector.record(DecisionRecord {
            tick,
            agent_id: 10,
            backend_used: BackendKind::Cpu,
            latency_us: 120,
            policy_mode: PolicyMode::Greedy,
            reason,
            discrete_branches: vec![branch_rec.clone()],
            continuous: None,
        });
    }
    inspector.flush().unwrap();

    assert_eq!(*callback_hits.lock().unwrap(), 3);
    assert_eq!(inspector.recent().len(), 2);
    assert_eq!(inspector.recent()[0].tick, 1);
    assert_eq!(inspector.recent()[1].tick, 2);

    let contents = fs::read_to_string(&tmp_jsonl).unwrap();
    let lines: Vec<&str> = contents.lines().collect();
    assert_eq!(lines.len(), 3);
    let parsed: DecisionRecord = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(parsed.agent_id, 10);

    let _ = fs::remove_file(&tmp_jsonl);
}

#[test]
fn continuous_head_clamps_to_bounds_and_records_mean_std_log_prob() {
    let spec = BotSpec {
        obs_dim: 4,
        action_spec: ActionSpec::Continuous {
            dim: 2,
            low: vec![-1.0, 0.0],
            high: vec![1.0, 2.0],
        },
        action_labels: vec![],
        default_safe_action: DefaultSafeAction {
            discrete: vec![],
            continuous: vec![0.0, 1.0],
        },
    };
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let (actions, reason, rec) = sample_continuous(
        &spec,
        &[5.0, -3.0],
        &[-1.0, -1.0],
        PolicyMode::Greedy,
        &mut rng,
        InspectLevel::Summary,
    );
    assert_eq!(actions, vec![1.0, 0.0]);
    assert_eq!(reason, DecisionReason::GreedyMaxProb);
    let rec = rec.unwrap();
    assert_eq!(rec.sampled_action, vec![1.0, 0.0]);
    assert!(rec.log_prob.is_finite());

    let (fallback_actions, fallback_reason, _) = sample_continuous(
        &spec,
        &[f32::NAN, 0.5],
        &[0.0, 0.0],
        PolicyMode::Stochastic { temperature: 1.0 },
        &mut rng,
        InspectLevel::Summary,
    );
    assert_eq!(fallback_actions, vec![0.0, 1.0]);
    assert_eq!(
        fallback_reason,
        DecisionReason::Fallback(FallbackCause::InvalidFloat)
    );
}
