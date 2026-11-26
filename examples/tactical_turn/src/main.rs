use std::path::PathBuf;
use std::process::ExitCode;

use bot_bridge::{BridgeGameEnv, BridgeServer};
use bot_core::{
    AgentAction, BotRuntime, BotRuntimeConfig, InspectLevel, InspectorConfig, PolicyMode,
};
use bot_runtime_ort::{OrtBackend, OrtConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tactical_turn::env::{TacticalTurnEnv, MAX_TURNS};

struct Args {
    mode: String,
    manifest: Option<PathBuf>,
    episodes: usize,
    seed: u64,
    log_jsonl: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        mode: String::new(),
        manifest: None,
        episodes: 100,
        seed: 99,
        log_jsonl: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--mode" => args.mode = it.next().ok_or("missing --mode")?,
            "--manifest" => {
                args.manifest = Some(PathBuf::from(it.next().ok_or("missing --manifest")?))
            }
            "--episodes" => {
                args.episodes = it
                    .next()
                    .ok_or("missing --episodes")?
                    .parse()
                    .map_err(|_| "invalid --episodes")?
            }
            "--seed" => {
                args.seed = it
                    .next()
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?
            }
            "--log-jsonl" => {
                args.log_jsonl = Some(PathBuf::from(it.next().ok_or("missing --log-jsonl")?))
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if args.mode.is_empty() {
        return Err("usage: tactical_turn --mode <bridge|eval> [...]".into());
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
            enable_directml: false,
            ..Default::default()
        },
    )
    .map_err(|e| format!("OrtBackend load failed: {e}"))?;

    let mut runtime = BotRuntime::new(
        manifest.spec,
        Box::new(backend),
        BotRuntimeConfig {
            policy_mode: PolicyMode::Greedy,
            seed: args.seed,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig {
                level: InspectLevel::FullDistribution,
                ring_capacity: 64,
                top_k: 3,
                jsonl_path: args.log_jsonl.clone(),
                agent_filter: None,
                tick_stride: 1,
            },
        },
        None,
    )
    .map_err(|e| format!("BotRuntime creation failed: {e}"))?;

    let mut env = TacticalTurnEnv::new();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed + 500);
    let mut sdk_actions: Vec<AgentAction> = Vec::new();

    let mut wins = 0usize;
    let mut losses = 0usize;
    let mut draws = 0usize;
    let mut hp_diff_sum = 0i32;

    for ep in 0..args.episodes {
        let mut snap = env.reset(args.seed + ep as u64);
        for turn in 0..MAX_TURNS {
            let obs_u0 = &snap.obs[0..20];
            let mask_u0 = &snap.masks[0..9];
            runtime
                .step_batch(turn as u64, &[0], obs_u0, Some(mask_u0), &mut sdk_actions)
                .map_err(|e| format!("step_batch error: {e}"))?;

            let act0 = sdk_actions[0].discrete[0];
            assert_eq!(
                mask_u0[act0 as usize], 1,
                "tactical_turn SDK emitted illegal masked action {act0}"
            );
            let act1 = env.valid_random_action(1, &mut rng);
            snap = env.step(&[act0, act1], &[]);
            if snap.terminated[0] != 0 || snap.truncated[0] != 0 {
                break;
            }
        }
        let hps = env.unit_hps();
        hp_diff_sum += hps[0] - hps[1];
        if hps[0] > hps[1] {
            wins += 1;
        } else if hps[1] > hps[0] {
            losses += 1;
        } else {
            draws += 1;
        }
    }

    runtime
        .inspector_mut()
        .flush()
        .map_err(|e| format!("flush error: {e}"))?;

    let win_rate = (wins as f32) / (args.episodes as f32);
    let mean_hp_diff = (hp_diff_sum as f32) / (args.episodes as f32);
    println!(
        "tactical_turn eval ({} episodes): wins={} losses={} draws={} | win_rate={:.1}% | mean_hp_diff={:+.1}",
        args.episodes,
        wins,
        losses,
        draws,
        win_rate * 100.0,
        mean_hp_diff
    );
    if let Some(sample) = runtime.inspector().recent().back() {
        println!(
            "Sample DecisionRecord: {}",
            serde_json::to_string(sample).unwrap_or_default()
        );
    }

    Ok(win_rate >= 0.75)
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
            let mut env = TacticalTurnEnv::new();
            if let Err(err) = BridgeServer::serve_stdio_ready(&mut env) {
                eprintln!("tactical_turn bridge error: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        "eval" => match run_eval(args) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => {
                eprintln!("tactical_turn eval did not meet win_rate >= 75% threshold");
                ExitCode::from(1)
            }
            Err(err) => {
                eprintln!("tactical_turn eval error: {err}");
                ExitCode::from(1)
            }
        },
        other => {
            eprintln!("unknown mode: {other}");
            ExitCode::from(2)
        }
    }
}
