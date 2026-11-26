use bot_bridge::BridgeGameEnv;
use tactical_turn::env::{TacticalTurnEnv, MAX_TURNS};

#[test]
fn initial_action_mask_blocks_illegal_moves_and_out_of_range_attacks() {
    let mut env = TacticalTurnEnv::new();
    let snap = env.reset(1);
    assert_eq!(env.spec().obs_dim, 20);
    assert_eq!(snap.agent_ids, vec![0, 1]);
    assert_eq!(snap.masks.len(), 2 * 9);

    // Agent 0 spawns at (0, 2) with HP=100, AP=3; agent 1 at (4, 2), dist=4, obstacle at (1, 2).
    // Actions: 0:Wait, 1:N(y-1), 2:S(y+1), 3:W(x-1), 4:E(x+1), 5:Melee, 6:Ranged, 7:Guard, 8:Heal
    let m0 = &snap.masks[0..9];
    assert_eq!(m0[0], 1, "wait must be legal");
    assert_eq!(m0[1], 1, "north (0,1) legal");
    assert_eq!(m0[2], 1, "south (0,3) legal");
    assert_eq!(m0[3], 0, "west off-grid blocked");
    assert_eq!(m0[4], 0, "east into obstacle (1,2) blocked");
    assert_eq!(m0[5], 0, "melee out of range blocked");
    assert_eq!(m0[6], 0, "ranged out of range (dist=4 > 3) blocked");
    assert_eq!(m0[7], 1, "guard legal");
    assert_eq!(m0[8], 0, "heal blocked at full HP");
}

#[test]
fn ranged_shot_and_heal_respect_cooldowns_and_ap_in_mask() {
    let mut env = TacticalTurnEnv::new();
    env.reset(2);

    // Move north (y=1) then east twice to reach dist <= 3 with clear line of sight
    env.step(&[1, 1], &[]); // (0,1) vs (4,1)
    let s2 = env.step(&[4, 3], &[]); // (1,1) vs (3,1) -> dist=2!
    assert_eq!(s2.masks[6], 1, "ranged shot legal at dist=2");

    let s3 = env.step(&[6, 0], &[]); // Agent 0 shoots Agent 1
    assert_eq!(s3.masks[6], 0, "ranged shot on cooldown after firing");
    assert_eq!(s3.masks[9 + 8], 1, "injured agent 1 with AP>=2 can heal");
}

#[test]
fn duel_terminates_when_unit_hp_reaches_zero_or_max_turns() {
    let mut env = TacticalTurnEnv::new();
    env.reset(3);
    let mut last = env.step(&[0, 0], &[]);
    for _ in 1..MAX_TURNS {
        last = env.step(&[0, 0], &[]);
    }
    assert!(last.truncated.iter().all(|&t| t == 1) || last.terminated.iter().all(|&d| d == 1));
}
