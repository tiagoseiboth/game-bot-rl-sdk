use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::cell::RefCell;

use bot_core::{
    AgentAction, BackendKind, BotRuntime, BotRuntimeConfig, CoreError, DecisionReason,
    DecisionRecord, FallbackCause, InspectLevel, InspectorConfig, PolicyMode,
};
use bot_runtime_ort::{OrtBackend, OrtConfig};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty CString"));
}

fn set_last_error(msg: impl AsRef<str>) {
    let clean = msg.as_ref().replace('\0', " ");
    let cstr = CString::new(clean)
        .unwrap_or_else(|_| CString::new("error string contained interior nul").expect("static"));
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cstr);
}

fn clear_last_error() {
    set_last_error("");
}

/// Status codes returned by all `bot-ffi` C-ABI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotStatus {
    Ok = 0,
    NullPointer = 1,
    InvalidUtf8 = 2,
    InvalidConfig = 3,
    InvalidManifest = 4,
    ChecksumMismatch = 5,
    DimensionMismatch = 6,
    RuntimeError = 7,
    PanicCaught = 255,
}

/// Detail level for probability-based decision logging.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotInspectLevelC {
    Off = 0,
    Summary = 1,
    FullDistribution = 2,
}

/// Inference backend used for a decision.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BotBackendKindC {
    #[default]
    Cpu = 0,
    DirectMl = 1,
    Stub = 2,
}

/// Reason explaining how a discrete/continuous action was produced.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BotDecisionReasonC {
    #[default]
    GreedyMaxProb = 0,
    SampledByProbability = 1,
    ReusedBetweenDecisionTicks = 2,
    FallbackInvalidFloat = 3,
    FallbackAllActionsMasked = 4,
    FallbackBackendError = 5,
    FallbackDimensionMismatch = 6,
}

/// C-ABI configuration passed to [`bot_runtime_create`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BotRuntimeConfigC {
    pub enable_directml: bool,
    pub gpu_batch_threshold: u32,
    pub directml_device_id: i32,
    pub decision_interval_ticks: u32,
    pub stochastic: bool,
    pub temperature: f32,
    pub seed: u64,
    pub inspect_level: BotInspectLevelC,
    pub top_k: u32,
    pub jsonl_log_path: *const c_char,
    pub ort_dylib_path: *const c_char,
}

/// Per-agent decision summary including action probability and Shannon entropy.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BotDecisionSummaryC {
    pub agent_id: u64,
    pub tick: u64,
    pub chosen_action: i32,
    pub chosen_prob: f32,
    pub entropy: f32,
    pub reason: BotDecisionReasonC,
    pub backend_used: BotBackendKindC,
    pub latency_us: u32,
}

/// Optional C callback invoked for each inspected decision record.
pub type BotDecisionCallbackC = Option<extern "C" fn(*const BotDecisionSummaryC, *mut c_void)>;

/// Opaque runtime handle owned by the C/C++ caller and freed with [`bot_runtime_destroy`].
pub struct BotRuntimeHandle {
    runtime: BotRuntime,
    scratch_actions: Vec<AgentAction>,
    batch_summaries: Arc<Mutex<Vec<BotDecisionSummaryC>>>,
}

#[derive(Clone, Copy)]
struct SendUserData(*mut c_void);
// Safety: The C caller owns `user_data` and guarantees it remains valid and thread-safe for the handle's lifetime.
unsafe impl Send for SendUserData {}
unsafe impl Sync for SendUserData {}

fn map_core_error(err: &CoreError) -> BotStatus {
    match err {
        CoreError::UnsupportedSchemaVersion(_) | CoreError::InvalidManifest(_) => {
            BotStatus::InvalidManifest
        }
        CoreError::InvalidSpec(_) => BotStatus::InvalidConfig,
        CoreError::ChecksumMismatch { .. } => BotStatus::ChecksumMismatch,
        CoreError::DimensionMismatch { .. } => BotStatus::DimensionMismatch,
        CoreError::BackendFailure(_) | CoreError::Io(_) => BotStatus::RuntimeError,
    }
}

fn map_reason(reason: DecisionReason) -> BotDecisionReasonC {
    match reason {
        DecisionReason::GreedyMaxProb => BotDecisionReasonC::GreedyMaxProb,
        DecisionReason::SampledByProbability => BotDecisionReasonC::SampledByProbability,
        DecisionReason::ReusedBetweenDecisionTicks => {
            BotDecisionReasonC::ReusedBetweenDecisionTicks
        }
        DecisionReason::Fallback(FallbackCause::InvalidFloat) => {
            BotDecisionReasonC::FallbackInvalidFloat
        }
        DecisionReason::Fallback(FallbackCause::AllActionsMasked) => {
            BotDecisionReasonC::FallbackAllActionsMasked
        }
        DecisionReason::Fallback(FallbackCause::BackendError) => {
            BotDecisionReasonC::FallbackBackendError
        }
        DecisionReason::Fallback(FallbackCause::DimensionMismatch) => {
            BotDecisionReasonC::FallbackDimensionMismatch
        }
    }
}

fn map_backend(kind: BackendKind) -> BotBackendKindC {
    match kind {
        BackendKind::Cpu => BotBackendKindC::Cpu,
        BackendKind::DirectMl => BotBackendKindC::DirectMl,
        BackendKind::Stub => BotBackendKindC::Stub,
    }
}

fn record_to_summary(rec: &DecisionRecord) -> BotDecisionSummaryC {
    let (chosen_action, chosen_prob, entropy) = rec
        .discrete_branches
        .first()
        .map(|b| (b.chosen_action, b.chosen_prob, b.entropy))
        .unwrap_or((-1, 0.0, 0.0));
    BotDecisionSummaryC {
        agent_id: rec.agent_id,
        tick: rec.tick,
        chosen_action,
        chosen_prob,
        entropy,
        reason: map_reason(rec.reason),
        backend_used: map_backend(rec.backend_used),
        latency_us: rec.latency_us,
    }
}

unsafe fn optional_c_path(ptr: *const c_char) -> Result<Option<PathBuf>, BotStatus> {
    if ptr.is_null() {
        return Ok(None);
    }
    // Safety: caller passed a non-null C string pointer.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let s = cstr.to_str().map_err(|_| {
        set_last_error("invalid UTF-8 in C string path");
        BotStatus::InvalidUtf8
    })?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(s)))
    }
}

fn ffi_guard<F>(f: F) -> BotStatus
where
    F: FnOnce() -> BotStatus,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => {
            set_last_error("unexpected Rust panic caught at FFI boundary");
            BotStatus::PanicCaught
        }
    }
}

/// Returns a sensible default [`BotRuntimeConfigC`] for C/C++ callers.
#[no_mangle]
pub extern "C" fn bot_runtime_default_config() -> BotRuntimeConfigC {
    BotRuntimeConfigC {
        enable_directml: true,
        gpu_batch_threshold: 128,
        directml_device_id: 0,
        decision_interval_ticks: 1,
        stochastic: false,
        temperature: 1.0,
        seed: 0,
        inspect_level: BotInspectLevelC::Off,
        top_k: 3,
        jsonl_log_path: ptr::null(),
        ort_dylib_path: ptr::null(),
    }
}

/// Creates a [`BotRuntimeHandle`] from a `bot_manifest.json` path and config.
///
/// # Safety
/// - `manifest_path` and `out_handle` must be valid, non-null pointers.
/// - `config` may be null to use defaults; if non-null, any string pointers inside must be valid nul-terminated UTF-8.
/// - `user_data` must remain valid for any callback invocations until `bot_runtime_destroy` completes.
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_create(
    manifest_path: *const c_char,
    config: *const BotRuntimeConfigC,
    callback: BotDecisionCallbackC,
    user_data: *mut c_void,
    out_handle: *mut *mut BotRuntimeHandle,
) -> BotStatus {
    ffi_guard(|| {
        if out_handle.is_null() || manifest_path.is_null() {
            set_last_error("manifest_path and out_handle must not be null");
            return BotStatus::NullPointer;
        }
        // Safety: `out_handle` was checked non-null.
        unsafe { *out_handle = ptr::null_mut() };

        // Safety: `manifest_path` was checked non-null.
        let manifest_str = match unsafe { CStr::from_ptr(manifest_path) }.to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("manifest_path is not valid UTF-8");
                return BotStatus::InvalidUtf8;
            }
        };

        let cfg = if config.is_null() {
            bot_runtime_default_config()
        } else {
            // Safety: `config` was checked non-null.
            unsafe { *config }
        };

        let jsonl_path = match unsafe { optional_c_path(cfg.jsonl_log_path) } {
            Ok(p) => p,
            Err(status) => return status,
        };
        let dylib_path = match unsafe { optional_c_path(cfg.ort_dylib_path) } {
            Ok(p) => p,
            Err(status) => return status,
        };

        let policy_mode = if cfg.stochastic {
            if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
                set_last_error("stochastic temperature must be finite and > 0");
                return BotStatus::InvalidConfig;
            }
            PolicyMode::Stochastic {
                temperature: cfg.temperature,
            }
        } else {
            PolicyMode::Greedy
        };

        let inspect_level = match cfg.inspect_level {
            BotInspectLevelC::Off => InspectLevel::Off,
            BotInspectLevelC::Summary => InspectLevel::Summary,
            BotInspectLevelC::FullDistribution => InspectLevel::FullDistribution,
        };

        let ort_cfg = OrtConfig {
            enable_directml: cfg.enable_directml,
            gpu_batch_threshold: (cfg.gpu_batch_threshold as usize).max(1),
            directml_device_id: cfg.directml_device_id,
            intra_threads: 1,
            force_cpu_on_dml_error: true,
            dylib_path,
        };

        let (backend, manifest) =
            match OrtBackend::from_manifest_path(Path::new(manifest_str), ort_cfg) {
                Ok(pair) => pair,
                Err(err) => {
                    set_last_error(err.to_string());
                    return map_core_error(&err);
                }
            };

        let batch_summaries = Arc::new(Mutex::new(Vec::new()));
        let summaries_sink = Arc::clone(&batch_summaries);
        let send_ud = SendUserData(user_data);

        let wrapped_cb: bot_core::DecisionCallback = Arc::new(move |rec: &DecisionRecord| {
            let summary = record_to_summary(rec);
            if let Ok(mut guard) = summaries_sink.lock() {
                guard.push(summary);
            }
            if let Some(cb) = callback {
                let ud = send_ud;
                cb(&summary as *const BotDecisionSummaryC, ud.0);
            }
        });

        let rt_cfg = BotRuntimeConfig {
            policy_mode,
            seed: cfg.seed,
            decision_interval_ticks: cfg.decision_interval_ticks.max(1),
            inspector_config: InspectorConfig {
                level: inspect_level,
                ring_capacity: 256,
                top_k: (cfg.top_k as usize).max(1),
                jsonl_path,
                agent_filter: None,
                tick_stride: 1,
            },
        };

        let runtime =
            match BotRuntime::new(manifest.spec, Box::new(backend), rt_cfg, Some(wrapped_cb)) {
                Ok(rt) => rt,
                Err(err) => {
                    set_last_error(err.to_string());
                    return map_core_error(&err);
                }
            };

        let boxed = Box::new(BotRuntimeHandle {
            runtime,
            scratch_actions: Vec::new(),
            batch_summaries,
        });
        // Safety: `out_handle` was checked non-null.
        unsafe { *out_handle = Box::into_raw(boxed) };
        clear_last_error();
        BotStatus::Ok
    })
}

/// Returns the observation vector length required per agent, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer created by [`bot_runtime_create`].
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_obs_dim(handle: *const BotRuntimeHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // Safety: `handle` is non-null and valid per caller contract.
    unsafe { (*handle).runtime.spec().obs_dim }
}

/// Returns the number of discrete branches per agent, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer created by [`bot_runtime_create`].
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_discrete_branches(handle: *const BotRuntimeHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // Safety: `handle` is non-null and valid per caller contract.
    unsafe { (*handle).runtime.spec().num_discrete_branches() }
}

/// Returns the action mask length required per agent, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer created by [`bot_runtime_create`].
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_action_mask_size(handle: *const BotRuntimeHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // Safety: `handle` is non-null and valid per caller contract.
    unsafe { (*handle).runtime.spec().action_mask_size() }
}

/// Returns the continuous action length per agent, or `0` if `handle` is null.
///
/// # Safety
/// `handle` must be null or a valid pointer created by [`bot_runtime_create`].
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_continuous_dim(handle: *const BotRuntimeHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // Safety: `handle` is non-null and valid per caller contract.
    unsafe { (*handle).runtime.spec().continuous_dim() }
}

/// Executes one batched inference + masking + probability inspection step for `batch_size` agents.
///
/// # Safety
/// - `handle` must be a valid pointer from [`bot_runtime_create`].
/// - When `batch_size > 0`, `agent_ids`, `obs_ptr`, and required output buffers (`out_discrete`, `out_continuous`)
///   must be non-null and point to at least the declared element counts.
/// - `mask_ptr` and `out_summaries` may be null when unused.
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_step_batch(
    handle: *mut BotRuntimeHandle,
    tick: u64,
    agent_ids: *const u64,
    obs_ptr: *const f32,
    obs_len: usize,
    mask_ptr: *const u8,
    mask_len: usize,
    batch_size: usize,
    out_discrete: *mut i32,
    out_discrete_len: usize,
    out_continuous: *mut f32,
    out_continuous_len: usize,
    out_summaries: *mut BotDecisionSummaryC,
    out_summaries_len: usize,
) -> BotStatus {
    ffi_guard(|| {
        if handle.is_null() {
            set_last_error("runtime handle is null");
            return BotStatus::NullPointer;
        }
        if batch_size == 0 {
            clear_last_error();
            return BotStatus::Ok;
        }
        if agent_ids.is_null() || obs_ptr.is_null() {
            set_last_error("agent_ids and obs_ptr must not be null when batch_size > 0");
            return BotStatus::NullPointer;
        }

        // Safety: `handle` is valid and non-null.
        let rt_handle = unsafe { &mut *handle };
        let spec = rt_handle.runtime.spec().clone();
        let branches = spec.num_discrete_branches();
        let cont_dim = spec.continuous_dim();
        let mask_size = spec.action_mask_size();

        if branches > 0 && (out_discrete.is_null() || out_discrete_len < batch_size * branches) {
            set_last_error("out_discrete buffer missing or too small");
            return if out_discrete.is_null() {
                BotStatus::NullPointer
            } else {
                BotStatus::DimensionMismatch
            };
        }
        if cont_dim > 0
            && (out_continuous.is_null() || out_continuous_len < batch_size * cont_dim)
        {
            set_last_error("out_continuous buffer missing or too small");
            return if out_continuous.is_null() {
                BotStatus::NullPointer
            } else {
                BotStatus::DimensionMismatch
            };
        }
        if !out_summaries.is_null() && out_summaries_len < batch_size {
            set_last_error("out_summaries buffer smaller than batch_size");
            return BotStatus::DimensionMismatch;
        }

        // Safety: pointers and lengths verified above.
        let ids_slice = unsafe { std::slice::from_raw_parts(agent_ids, batch_size) };
        let obs_slice = unsafe { std::slice::from_raw_parts(obs_ptr, obs_len) };
        let mask_slice = if mask_ptr.is_null() || mask_size == 0 {
            None
        } else {
            // Safety: `mask_ptr` is non-null with caller-provided `mask_len`.
            Some(unsafe { std::slice::from_raw_parts(mask_ptr, mask_len) })
        };

        if let Ok(mut guard) = rt_handle.batch_summaries.lock() {
            guard.clear();
        }

        if let Err(err) = rt_handle.runtime.step_batch(
            tick,
            ids_slice,
            obs_slice,
            mask_slice,
            &mut rt_handle.scratch_actions,
        ) {
            set_last_error(err.to_string());
            return map_core_error(&err);
        }

        if branches > 0 {
            // Safety: `out_discrete` verified non-null and large enough.
            let out_d = unsafe { std::slice::from_raw_parts_mut(out_discrete, batch_size * branches) };
            for (i, act) in rt_handle.scratch_actions.iter().enumerate() {
                let dst = &mut out_d[i * branches..(i + 1) * branches];
                dst.copy_from_slice(&act.discrete);
            }
        }
        if cont_dim > 0 {
            // Safety: `out_continuous` verified non-null and large enough.
            let out_c =
                unsafe { std::slice::from_raw_parts_mut(out_continuous, batch_size * cont_dim) };
            for (i, act) in rt_handle.scratch_actions.iter().enumerate() {
                let dst = &mut out_c[i * cont_dim..(i + 1) * cont_dim];
                dst.copy_from_slice(&act.continuous);
            }
        }

        if !out_summaries.is_null() {
            // Safety: `out_summaries` verified non-null and >= batch_size.
            let dst_summaries = unsafe { std::slice::from_raw_parts_mut(out_summaries, batch_size) };
            let recorded = rt_handle
                .batch_summaries
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            if recorded.len() == batch_size {
                dst_summaries.copy_from_slice(&recorded);
            } else {
                for (i, act) in rt_handle.scratch_actions.iter().enumerate() {
                    dst_summaries[i] = BotDecisionSummaryC {
                        agent_id: ids_slice[i],
                        tick,
                        chosen_action: act.discrete.first().copied().unwrap_or(-1),
                        chosen_prob: 0.0,
                        entropy: 0.0,
                        reason: map_reason(act.reason),
                        backend_used: BotBackendKindC::Cpu,
                        latency_us: 0,
                    };
                }
            }
        }

        clear_last_error();
        BotStatus::Ok
    })
}

/// Copies the thread-local last error message into `out_buf` (nul-terminated) and returns full byte length.
///
/// # Safety
/// If `buf_len > 0`, `out_buf` must point to at least `buf_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_last_error(out_buf: *mut c_char, buf_len: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let msg = slot.borrow();
        let bytes = msg.as_bytes_with_nul();
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = bytes.len().min(buf_len);
            // Safety: `out_buf` is non-null with at least `buf_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, copy_len);
                *out_buf.add(copy_len - 1) = 0;
            }
        }
        bytes.len().saturating_sub(1)
    })
}

/// Destroys a [`BotRuntimeHandle`] allocated by [`bot_runtime_create`]. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be null or a valid pointer previously returned by [`bot_runtime_create`] and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn bot_runtime_destroy(handle: *mut BotRuntimeHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            // Safety: `handle` came from `Box::into_raw` and is freed once.
            drop(unsafe { Box::from_raw(handle) });
        }
    }));
}
