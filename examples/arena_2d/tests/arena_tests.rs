use arena_2d::env::{Arena2dEnv, ARENA_HALF_EXTENT, MAX_TICKS};
use bot_bridge::BridgeGameEnv;

#[test]
fn reset_is_deterministic_by_seed_and_matches_spec_dims() {
    let mut env_a = Arena2dEnv::new();
    let mut env_b = Arena2dEnv::new();

    let snap_a = env_a.reset(77);
    let snap_b = env_b.reset(77);

    assert_eq!(snap_a, snap_b);
    assert_eq!(snap_a.agent_ids.len(), 4);
    assert_eq!(snap_a.obs.len(), 4 * env_a.spec().obs_dim);
    assert_eq!(env_a.spec().obs_dim, 16);
    assert_eq!(snap_a.masks.len(), 4 * 2);
}

#[test]
fn dash_sets_cooldown_and_masks_dash_action() {
    let mut env = Arena2dEnv::new();
    let initial = env.reset(12);
    assert_eq!(&initial.masks[0..2], &[1, 1]);

    // Agent 0 uses dash (discrete=1); others cruise (discrete=0)
    let discrete = [1, 0, 0, 0];
    let continuous = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let after = env.step(&discrete, &continuous);

    assert_eq!(&after.masks[0..2], &[1, 0]);
    assert_eq!(&after.masks[2..4], &[1, 1]);
}

#[test]
fn episode_terminates_cleanly_at_max_ticks_and_clamps_bounds() {
    let mut env = Arena2dEnv::new();
    env.reset(5);

    let discrete = [0, 0, 0, 0];
    let continuous = [1.0f32; 8];
    let mut last = env.step(&discrete, &continuous);
    for _ in 1..MAX_TICKS {
        last = env.step(&discrete, &continuous);
        for a in 0..4 {
            let x = last.obs[a * 16] * ARENA_HALF_EXTENT;
            let y = last.obs[a * 16 + 1] * ARENA_HALF_EXTENT;
            assert!(x.abs() <= ARENA_HALF_EXTENT + 1e-4);
            assert!(y.abs() <= ARENA_HALF_EXTENT + 1e-4);
        }
    }
    assert!(last.truncated.iter().all(|&t| t == 1) || last.terminated.iter().all(|&t| t == 1));
}
