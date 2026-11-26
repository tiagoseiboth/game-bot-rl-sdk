use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bot_core::{BackendKind, InferenceBackend};
use bot_runtime_ort::{OrtBackend, OrtConfig};

struct BenchRow {
    provider: &'static str,
    batch: usize,
    mean_us: f64,
    p50_us: f64,
    p95_us: f64,
}

fn percentile(sorted: &[u128], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as f64
}

fn run_suite(
    manifest_path: &Path,
    label: &'static str,
    cfg: OrtConfig,
    expected_kind: BackendKind,
    batches: &[usize],
    warmup: usize,
    iters: usize,
) -> Result<Vec<BenchRow>, String> {
    let (backend, manifest) =
        OrtBackend::from_manifest_path(manifest_path, cfg).map_err(|e| e.to_string())?;
    let obs_dim = manifest.spec.obs_dim;
    let mut rows = Vec::with_capacity(batches.len());

    for &batch in batches {
        let obs: Vec<f32> = (0..(batch * obs_dim))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
            .collect();

        for _ in 0..warmup {
            let out = backend.infer_batch(&obs, batch).map_err(|e| e.to_string())?;
            if out.backend_used != expected_kind {
                return Err(format!(
                    "{label} batch={batch}: expected {expected_kind:?}, got {:?}",
                    out.backend_used
                ));
            }
        }

        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = backend.infer_batch(&obs, batch).map_err(|e| e.to_string())?;
            samples.push(t0.elapsed().as_nanos());
            if out.backend_used != expected_kind {
                return Err(format!(
                    "{label} batch={batch}: expected {expected_kind:?}, got {:?}",
                    out.backend_used
                ));
            }
        }
        samples.sort_unstable();
        let sum_ns: u128 = samples.iter().sum();
        let mean_us = (sum_ns as f64 / samples.len() as f64) / 1000.0;
        let p50_us = percentile(&samples, 0.50) / 1000.0;
        let p95_us = percentile(&samples, 0.95) / 1000.0;
        rows.push(BenchRow {
            provider: label,
            batch,
            mean_us,
            p50_us,
            p95_us,
        });
    }
    Ok(rows)
}

fn main() -> ExitCode {
    let mut manifest: Option<PathBuf> = None;
    let mut iters = 200usize;
    let mut warmup = 20usize;

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--manifest" => manifest = it.next().map(PathBuf::from),
            "--iters" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    iters = v;
                }
            }
            "--warmup" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    warmup = v;
                }
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(manifest_path) = manifest else {
        eprintln!("usage: bench_inference --manifest <path> [--iters 200] [--warmup 20]");
        return ExitCode::from(2);
    };

    let batches = [1usize, 16, 64, 128, 512, 1024];
    let mut all_rows = Vec::new();

    match run_suite(
        &manifest_path,
        "CPU (1 thread)",
        OrtConfig {
            enable_directml: false,
            intra_threads: 1,
            ..Default::default()
        },
        BackendKind::Cpu,
        &batches,
        warmup,
        iters,
    ) {
        Ok(r) => all_rows.extend(r),
        Err(e) => {
            eprintln!("CPU(1) bench failed: {e}");
            return ExitCode::from(1);
        }
    }

    match run_suite(
        &manifest_path,
        "CPU (4 threads)",
        OrtConfig {
            enable_directml: false,
            intra_threads: 4,
            ..Default::default()
        },
        BackendKind::Cpu,
        &batches,
        warmup,
        iters,
    ) {
        Ok(r) => all_rows.extend(r),
        Err(e) => {
            eprintln!("CPU(4) bench failed: {e}");
            return ExitCode::from(1);
        }
    }

    match run_suite(
        &manifest_path,
        "DirectML (RX 9060 XT)",
        OrtConfig {
            enable_directml: true,
            gpu_batch_threshold: 1,
            directml_device_id: 0,
            force_cpu_on_dml_error: false,
            ..Default::default()
        },
        BackendKind::DirectMl,
        &batches,
        warmup,
        iters,
    ) {
        Ok(r) => all_rows.extend(r),
        Err(e) => {
            eprintln!("DirectML bench failed: {e}");
            return ExitCode::from(1);
        }
    }

    println!("| Provider | Batch | Mean (us) | p50 (us) | p95 (us) |");
    println!("|---|---:|---:|---:|---:|");
    for row in &all_rows {
        println!(
            "| {} | {} | {:.1} | {:.1} | {:.1} |",
            row.provider, row.batch, row.mean_us, row.p50_us, row.p95_us
        );
    }

    ExitCode::SUCCESS
}
