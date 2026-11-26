use bot_bridge::{BridgeGameEnv, StepSnapshot};
use bot_core::{ActionSpec, BotSpec, DefaultSafeAction};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub const GRID_SIZE: i32 = 5;
pub const MAX_TURNS: u32 = 40;
const MAX_HP: i32 = 100;
const MAX_AP: i32 = 4;

const OBSTACLES: [(i32, i32); 2] = [(1, 2), (3, 2)];

#[derive(Debug, Clone)]
struct Unit {
    x: i32,
    y: i32,
    hp: i32,
    ap: i32,
    ranged_cd: i32,
    heal_cd: i32,
    guarding: bool,
}

/// 5x5 turn-based tactical grid duel with strict dynamic action masking.
pub struct TacticalTurnEnv {
    spec: BotSpec,
    turn: u32,
    units: [Unit; 2],
}

impl Default for TacticalTurnEnv {
    fn default() -> Self {
        Self::new()
    }
}

fn is_obstacle(x: i32, y: i32) -> bool {
    OBSTACLES.contains(&(x, y))
}

fn in_bounds(x: i32, y: i32) -> bool {
    (0..GRID_SIZE).contains(&x) && (0..GRID_SIZE).contains(&y)
}

fn manhattan(a: &Unit, b: &Unit) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}

impl TacticalTurnEnv {
    pub fn new() -> Self {
        let spec = BotSpec {
            obs_dim: 20,
            action_spec: ActionSpec::Discrete { n: 9 },
            action_labels: vec![
                "wait".into(),
                "move_north".into(),
                "move_south".into(),
                "move_west".into(),
                "move_east".into(),
                "melee_attack".into(),
                "ranged_shot".into(),
                "guard".into(),
                "heal".into(),
            ],
            default_safe_action: DefaultSafeAction {
                discrete: vec![0],
                continuous: vec![],
            },
        };
        let mut env = Self {
            spec,
            turn: 0,
            units: [
                Unit {
                    x: 0,
                    y: 2,
                    hp: MAX_HP,
                    ap: 3,
                    ranged_cd: 0,
                    heal_cd: 0,
                    guarding: false,
                },
                Unit {
                    x: 4,
                    y: 2,
                    hp: MAX_HP,
                    ap: 3,
                    ranged_cd: 0,
                    heal_cd: 0,
                    guarding: false,
                },
            ],
        };
        env.reset(0);
        env
    }

    pub fn unit_hps(&self) -> [i32; 2] {
        [self.units[0].hp, self.units[1].hp]
    }

    pub fn action_mask_for(&self, idx: usize) -> [u8; 9] {
        let u = &self.units[idx];
        let enemy = &self.units[1 - idx];
        let mut m = [0u8; 9];
        m[0] = 1; // wait always legal

        let can_step = |nx: i32, ny: i32| -> u8 {
            u8::from(in_bounds(nx, ny) && !is_obstacle(nx, ny) && !(nx == enemy.x && ny == enemy.y))
        };
        m[1] = can_step(u.x, u.y - 1);
        m[2] = can_step(u.x, u.y + 1);
        m[3] = can_step(u.x - 1, u.y);
        m[4] = can_step(u.x + 1, u.y);

        let dist = manhattan(u, enemy);
        m[5] = u8::from(dist == 1 && u.ap >= 1);
        m[6] = u8::from((2..=3).contains(&dist) && u.ap >= 1 && u.ranged_cd == 0);
        m[7] = u8::from(u.ap >= 1);
        m[8] = u8::from(u.hp < MAX_HP && u.ap >= 2 && u.heal_cd == 0);
        m
    }

    pub fn valid_random_action(&self, idx: usize, rng: &mut ChaCha8Rng) -> i32 {
        let mask = self.action_mask_for(idx);
        let legal: Vec<i32> = mask
            .iter()
            .enumerate()
            .filter_map(|(a, &ok)| (ok != 0).then_some(a as i32))
            .collect();
        legal[rng.gen_range(0..legal.len())]
    }

    fn obs_for(&self, idx: usize) -> [f32; 20] {
        let u = &self.units[idx];
        let e = &self.units[1 - idx];
        let dist = manhattan(u, e) as f32;
        let passable = |nx: i32, ny: i32| -> f32 {
            if in_bounds(nx, ny) && !is_obstacle(nx, ny) {
                1.0
            } else {
                0.0
            }
        };
        [
            u.x as f32 / 4.0,
            u.y as f32 / 4.0,
            u.hp as f32 / (MAX_HP as f32),
            u.ap as f32 / (MAX_AP as f32),
            u.ranged_cd as f32 / 2.0,
            u.heal_cd as f32 / 3.0,
            if u.guarding { 1.0 } else { 0.0 },
            e.x as f32 / 4.0,
            e.y as f32 / 4.0,
            (e.x - u.x) as f32 / 4.0,
            (e.y - u.y) as f32 / 4.0,
            dist / 8.0,
            e.hp as f32 / (MAX_HP as f32),
            e.ap as f32 / (MAX_AP as f32),
            e.ranged_cd as f32 / 2.0,
            if e.guarding { 1.0 } else { 0.0 },
            passable(u.x, u.y - 1),
            passable(u.x, u.y + 1),
            passable(u.x - 1, u.y),
            passable(u.x + 1, u.y),
        ]
    }

    fn snapshot(&self, rewards: Vec<f32>, terminated: u8, truncated: u8) -> StepSnapshot {
        let mut obs = Vec::with_capacity(40);
        obs.extend_from_slice(&self.obs_for(0));
        obs.extend_from_slice(&self.obs_for(1));

        let mut masks = Vec::with_capacity(18);
        masks.extend_from_slice(&self.action_mask_for(0));
        masks.extend_from_slice(&self.action_mask_for(1));

        StepSnapshot {
            agent_ids: vec![0, 1],
            obs,
            masks,
            rewards,
            terminated: vec![terminated, terminated],
            truncated: vec![truncated, truncated],
        }
    }
}

impl BridgeGameEnv for TacticalTurnEnv {
    fn spec(&self) -> &BotSpec {
        &self.spec
    }

    fn reset(&mut self, _seed: u64) -> StepSnapshot {
        self.turn = 0;
        self.units = [
            Unit {
                x: 0,
                y: 2,
                hp: MAX_HP,
                ap: 3,
                ranged_cd: 0,
                heal_cd: 0,
                guarding: false,
            },
            Unit {
                x: 4,
                y: 2,
                hp: MAX_HP,
                ap: 3,
                ranged_cd: 0,
                heal_cd: 0,
                guarding: false,
            },
        ];
        self.snapshot(vec![0.0, 0.0], 0, 0)
    }

    fn step(&mut self, discrete: &[i32], _continuous: &[f32]) -> StepSnapshot {
        let prev_dist = manhattan(&self.units[0], &self.units[1]);
        let m0 = self.action_mask_for(0);
        let m1 = self.action_mask_for(1);
        let a0 = usize::try_from(discrete[0])
            .ok()
            .filter(|&a| a < 9 && m0[a] == 1)
            .unwrap_or(0);
        let a1 = usize::try_from(discrete[1])
            .ok()
            .filter(|&a| a < 9 && m1[a] == 1)
            .unwrap_or(0);
        let chosen = [a0, a1];

        let mut used_ranged = [false; 2];
        let mut used_heal = [false; 2];

        for u in &mut self.units {
            u.guarding = false;
        }

        // Phase 1: movement, guard, heal
        for (i, &act) in chosen.iter().enumerate() {
            let (nx, ny) = match act {
                1 => (self.units[i].x, self.units[i].y - 1),
                2 => (self.units[i].x, self.units[i].y + 1),
                3 => (self.units[i].x - 1, self.units[i].y),
                4 => (self.units[i].x + 1, self.units[i].y),
                _ => (self.units[i].x, self.units[i].y),
            };
            let other = &self.units[1 - i];
            if (1..=4).contains(&act)
                && in_bounds(nx, ny)
                && !is_obstacle(nx, ny)
                && !(nx == other.x && ny == other.y)
            {
                self.units[i].x = nx;
                self.units[i].y = ny;
            } else if act == 7 && self.units[i].ap >= 1 {
                self.units[i].ap -= 1;
                self.units[i].guarding = true;
            } else if act == 8
                && self.units[i].hp < MAX_HP
                && self.units[i].ap >= 2
                && self.units[i].heal_cd == 0
            {
                self.units[i].ap -= 2;
                self.units[i].hp = (self.units[i].hp + 20).min(MAX_HP);
                self.units[i].heal_cd = 3;
                used_heal[i] = true;
            } else if act == 0 {
                self.units[i].ap = (self.units[i].ap + 1).min(MAX_AP);
            }
        }

        // Phase 2: simultaneous attack resolution
        let mut dmg_dealt = [0i32; 2];
        let mut dmg_taken = [0i32; 2];
        let dist_after_move = manhattan(&self.units[0], &self.units[1]);

        for (i, &act) in chosen.iter().enumerate() {
            let target = 1 - i;
            if act == 5 && dist_after_move <= 2 && self.units[i].ap >= 1 {
                self.units[i].ap -= 1;
                let dmg = if self.units[target].guarding { 14 } else { 28 };
                dmg_dealt[i] += dmg;
                dmg_taken[target] += dmg;
            } else if act == 6
                && (1..=3).contains(&dist_after_move)
                && self.units[i].ap >= 1
                && self.units[i].ranged_cd == 0
            {
                self.units[i].ap -= 1;
                self.units[i].ranged_cd = 2;
                used_ranged[i] = true;
                let dmg = if self.units[target].guarding { 9 } else { 18 };
                dmg_dealt[i] += dmg;
                dmg_taken[target] += dmg;
            }
        }

        for i in 0..2 {
            self.units[i].hp = (self.units[i].hp - dmg_taken[i]).max(0);
            if !used_ranged[i] && self.units[i].ranged_cd > 0 {
                self.units[i].ranged_cd -= 1;
            }
            if !used_heal[i] && self.units[i].heal_cd > 0 {
                self.units[i].heal_cd -= 1;
            }
            self.units[i].ap = (self.units[i].ap + 1).min(MAX_AP);
        }

        self.turn += 1;
        let new_dist = manhattan(&self.units[0], &self.units[1]);
        let dead0 = self.units[0].hp == 0;
        let dead1 = self.units[1].hp == 0;
        let terminated = u8::from(dead0 || dead1);
        let truncated = u8::from(terminated == 0 && self.turn >= MAX_TURNS);

        let mut rewards = vec![0.0f32; 2];
        for i in 0..2 {
            rewards[i] += 0.03 * (dmg_dealt[i] as f32) - 0.02 * (dmg_taken[i] as f32) - 0.01;
            if prev_dist > 2 {
                rewards[i] += 0.05 * ((prev_dist - new_dist) as f32);
            }
        }
        if dead1 && !dead0 {
            rewards[0] += 1.5;
            rewards[1] -= 1.0;
        } else if dead0 && !dead1 {
            rewards[1] += 1.5;
            rewards[0] -= 1.0;
        }

        self.snapshot(rewards, terminated, truncated)
    }
}
