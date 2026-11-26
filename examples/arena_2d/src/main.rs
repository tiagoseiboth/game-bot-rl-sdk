use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use arena_2d::env::{Arena2dEnv, MAX_TICKS};
use bot_bridge::{BridgeGameEnv, BridgeServer};
use bot_core::{
    AgentAction, BotRuntime, BotRuntimeConfig, InspectLevel, InspectorConfig, PolicyMode,
};
use bot_runtime_ort::{OrtBackend, OrtConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

struct Args {
    mode: String,
    manifest: Option<PathBuf>,
    episodes: usize,
    seed: u64,
    decision_interval: u32,
    enable_directml: bool,
    log_jsonl: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        mode: String::new(),
        manifest: None,
        episodes: 30,
        seed: 42,
        decision_interval: 1,
        enable_directml: false,
        log_jsonl: None,
    };

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--mode" => args.mode = it.next().ok_or("missing --mode value")?,
            "--manifest" => {
                args.manifest = Some(PathBuf::from(it.next().ok_or("missing --manifest value")?))
            }
            "--episodes" => {
                args.episodes = it
                    .next()
                    .ok_or("missing --episodes value")?
                    .parse()
                    .map_err(|_| "invalid --episodes")?
            }
            "--seed" => {
                args.seed = it
                    .next()
                    .ok_or("missing --seed value")?
                    .parse()
                    .map_err(|_| "invalid --seed")?
            }
            "--decision-interval" => {
                args.decision_interval = it
                    .next()
                    .ok_or("missing --decision-interval value")?
                    .parse()
                    .map_err(|_| "invalid --decision-interval")?
            }
            "--enable-directml" => args.enable_directml = true,
            "--log-jsonl" => {
                args.log_jsonl = Some(PathBuf::from(
                    it.next().ok_or("missing --log-jsonl value")?,
                ))
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if args.mode.is_empty() {
        return Err("usage: arena_2d --mode <bridge|eval> [...]".into());
    }
    Ok(args)
}

fn run_eval(args: Args) -> Result<bool, String> {
    let manifest_path = args.manifest.ok_or("--manifest required in eval mode")?;
    if let Some(jsonl) = &args.log_jsonl {
        if jsonl.exists() {
            let _ = std::fs::remove_file(jsonl);
        }
    }

    let (backend, manifest) = OrtBackend::from_manifest_path(
        &manifest_path,
        OrtConfig {
            enable_directml: args.enable_directml,
            gpu_batch_threshold: 2,
            ..Default::default()
        },
    )
    .map_err(|e| format!("failed to load OrtBackend: {e}"))?;

    let mut runtime = BotRuntime::new(
        manifest.spec,
        Box::new(backend),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: args.seed,
            decision_interval_ticks: args.decision_interval.max(1),
            inspector_config: InspectorConfig {
                level: InspectLevel::FullDistribution,
                ring_capacity: 64,
                top_k: 2,
                jsonl_path: args.log_jsonl.clone(),
                agent_filter: Some(vec![0]),
                tick_stride: 10,
            },
        },
        None,
    )
    .map_err(|e| format!("failed to build BotRuntime: {e}"))?;

    let mut env = Arena2dEnv::new();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed + 1000);
    let mut sdk_actions: Vec<AgentAction> = Vec::new();

    let mut team_a_total = 0.0f32;
    let mut team_b_total = 0.0f32;
    let mut wins = 0usize;
    let mut total_step_us = 0u128;
    let mut total_steps = 0usize;

    for ep in 0..args.episodes {
        let mut snap = env.reset(args.seed + ep as u64);
        for tick in 0..MAX_TICKS {
            let obs_team_a = &snap.obs[0..2 * 16];
            let mask_team_a = &snap.masks[0..2 * 2];

            let t0 = Instant::now();
            runtime
                .step_batch(
                    tick as u64,
                    &[0, 1],
                    obs_team_a,
                    Some(mask_team_a),
                    &mut sdk_actions,
                )
                .map_err(|e| format!("runtime step_batch failed: {e}"))?;
            total_step_us += t0.elapsed().as_micros();
            total_steps += 1;

            // Verify action masking strictly respected
            for (a_idx, act) in sdk_actions.iter().enumerate() {
                let d = act.discrete[0] as usize;
                assert_eq!(
                    mask_team_a[a_idx * 2 + d],
                    1,
                    "SDK emitted masked discrete action!"
                );
            }

            let (r2_d, r2_c) = env.valid_random_action(2, &mut rng);
            let (r3_d, r3_c) = env.valid_random_action(3, &mut rng);

            let discrete = [sdk_actions[0].discrete[0], sdk_actions[1].discrete[0], r2_d, r3_d];
            let continuous = [
                sdk_actions[0].continuous[0],
                sdk_actions[0].continuous[1],
                sdk_actions[1].continuous[0],
                sdk_actions[1].continuous[1],
                r2_c[0],
                r2_c[1],
                r3_c[0],
                r3_c[1],
            ];
            snap = env.step(&discrete, &continuous);
        }

        let scores = env.scores();
        let team_a = scores[0] + scores[1];
        let team_b = scores[2] + scores[3];
        team_a_total += team_a;
        team_b_total += team_b;
        if team_a > team_b {
            wins += 1;
        }
    }

    runtime
        .inspector_mut()
        .flush()
        .map_err(|e| format!("failed to flush inspector: {e}"))?;

    let win_rate = (wins as f32) / (args.episodes as f32);
    let mean_a = team_a_total / (args.episodes as f32);
    let mean_b = team_b_total / (args.episodes as f32);
    let mean_us = (total_step_us as f64) / (total_steps.max(1) as f64);

    println!(
        "arena_2d eval ({} episodes): SDK_TeamA={:.2} vs Random_TeamB={:.2} | win_rate={:.1}% | mean_infer_us={:.1}",
        args.episodes,
        mean_a,
        mean_b,
        win_rate * 100.0,
        mean_us
    );
    if let Some(sample) = runtime.inspector().recent().back() {
        println!(
            "Sample DecisionRecord: {}",
            serde_json::to_string(sample).unwrap_or_default()
        );
    }

    Ok(mean_a > mean_b && win_rate >= 0.70)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    match args.mode.as_str() {
        "bridge" => {
            let mut env = Arena2dEnv::new();
            if let Err(err) = BridgeServer::serve_stdio_ready(&mut env) {
                eprintln!("arena_2d bridge error: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        "eval" => match run_eval(args) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => {
                eprintln!("arena_2d eval did not meet win_rate >= 70% threshold");
                ExitCode::from(1)
            }
            Err(err) => {
                eprintln!("arena_2d eval error: {err}");
                ExitCode::from(1)
            }
        },
        other => {
            eprintln!("unknown mode: {other}");
            ExitCode::from(2)
        }
    }
}
