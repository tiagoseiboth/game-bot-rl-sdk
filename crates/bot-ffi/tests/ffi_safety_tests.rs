use std::ffi::{c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use bot_ffi::{
    bot_runtime_action_mask_size, bot_runtime_continuous_dim, bot_runtime_create,
    bot_runtime_default_config, bot_runtime_destroy, bot_runtime_discrete_branches,
    bot_runtime_last_error, bot_runtime_obs_dim, bot_runtime_step_batch, BotDecisionSummaryC,
    BotInspectLevelC, BotRuntimeHandle, BotStatus,
};

fn discrete_manifest_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("test_fixtures")
        .join("ort")
        .join("discrete")
        .join("bot_manifest.json")
}

#[test]
fn rejects_null_pointers_and_invalid_utf8_without_panicking() {
    let mut handle: *mut BotRuntimeHandle = ptr::null_mut();
    let cfg = bot_runtime_default_config();

    let status_null_path =
        unsafe { bot_runtime_create(ptr::null(), &cfg, None, ptr::null_mut(), &mut handle) };
    assert_eq!(status_null_path, BotStatus::NullPointer);
    assert!(handle.is_null());

    let mut err_buf = [0i8; 256];
    let err_len = unsafe { bot_runtime_last_error(err_buf.as_mut_ptr(), err_buf.len()) };
    assert!(err_len > 0);
    let err_str = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
    assert!(!err_str.is_empty());

    let bad_utf8 = [0xffu8 as i8, 0x00];
    let status_bad_utf8 = unsafe {
        bot_runtime_create(bad_utf8.as_ptr(), &cfg, None, ptr::null_mut(), &mut handle)
    };
    assert_eq!(status_bad_utf8, BotStatus::InvalidUtf8);

    let status_null_out = unsafe {
        bot_runtime_create(
            CString::new("missing.json").unwrap().as_ptr(),
            &cfg,
            None,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(status_null_out, BotStatus::NullPointer);
}

#[test]
fn destroy_null_handle_is_noop() {
    unsafe { bot_runtime_destroy(ptr::null_mut()) };
}

extern "C" fn count_callback(summary: *const BotDecisionSummaryC, user_data: *mut c_void) {
    assert!(!summary.is_null());
    assert!(!user_data.is_null());
    let counter = unsafe { &*(user_data as *const AtomicUsize) };
    counter.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn end_to_end_ffi_step_batch_invokes_callback_and_fills_summaries() {
    let manifest_c = CString::new(discrete_manifest_path().to_str().unwrap()).unwrap();
    let dylib_c = CString::new(r"e:\IA\runtime\bin\onnxruntime.dll").unwrap();
    let mut cfg = bot_runtime_default_config();
    cfg.enable_directml = false;
    cfg.inspect_level = BotInspectLevelC::FullDistribution;
    cfg.ort_dylib_path = dylib_c.as_ptr();

    let cb_count = AtomicUsize::new(0);
    let mut handle: *mut BotRuntimeHandle = ptr::null_mut();

    let status = unsafe {
        bot_runtime_create(
            manifest_c.as_ptr(),
            &cfg,
            Some(count_callback),
            (&cb_count as *const AtomicUsize) as *mut c_void,
            &mut handle,
        )
    };
    assert_eq!(status, BotStatus::Ok);
    assert!(!handle.is_null());

    assert_eq!(unsafe { bot_runtime_obs_dim(handle) }, 4);
    assert_eq!(unsafe { bot_runtime_discrete_branches(handle) }, 1);
    assert_eq!(unsafe { bot_runtime_action_mask_size(handle) }, 3);
    assert_eq!(unsafe { bot_runtime_continuous_dim(handle) }, 0);

    let agent_ids = [10u64, 20, 30, 40];
    let obs = [
        1.0f32, 0.2, -0.5, 0.3, -0.8, 0.6, 0.4, -0.2, 1.0, 0.2, -0.5, 0.3, -0.8, 0.6, 0.4, -0.2,
    ];
    let masks = [
        1u8, 1, 1, 1, 1, 1, 1, 0, 0, // force action 0 on agent 30
        1, 1, 1,
    ];
    let mut out_discrete = [-1i32; 4];
    let mut summaries = [BotDecisionSummaryC::default(); 4];

    let step_status = unsafe {
        bot_runtime_step_batch(
            handle,
            0,
            agent_ids.as_ptr(),
            obs.as_ptr(),
            obs.len(),
            masks.as_ptr(),
            masks.len(),
            4,
            out_discrete.as_mut_ptr(),
            out_discrete.len(),
            ptr::null_mut(),
            0,
            summaries.as_mut_ptr(),
            summaries.len(),
        )
    };
    assert_eq!(step_status, BotStatus::Ok);
    assert_eq!(cb_count.load(Ordering::SeqCst), 4);
    assert_eq!(out_discrete[2], 0);
    for (i, summary) in summaries.iter().enumerate() {
        assert_eq!(summary.agent_id, agent_ids[i]);
        assert_eq!(summary.chosen_action, out_discrete[i]);
        assert!(summary.chosen_prob > 0.0 && summary.chosen_prob <= 1.0);
        assert!(summary.entropy >= 0.0);
    }

    let bad_status = unsafe {
        bot_runtime_step_batch(
            handle,
            1,
            agent_ids.as_ptr(),
            obs.as_ptr(),
            2,
            masks.as_ptr(),
            masks.len(),
            4,
            out_discrete.as_mut_ptr(),
            out_discrete.len(),
            ptr::null_mut(),
            0,
            summaries.as_mut_ptr(),
            summaries.len(),
        )
    };
    assert_eq!(bad_status, BotStatus::DimensionMismatch);

    unsafe { bot_runtime_destroy(handle) };
}
