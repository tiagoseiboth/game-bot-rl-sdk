use bot_bridge::{BridgeGameEnv, StepSnapshot};
use bot_core::{ActionSpec, BotSpec, DefaultSafeAction};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub const ARENA_HALF_EXTENT: f32 = 10.0;
pub const MAX_TICKS: u32 = 150;
const NUM_AGENTS: usize = 4;
const NUM_ORBS: usize = 3;
const NUM_HAZARDS: usize = 2;
const ORB_PICKUP_RADIUS: f32 = 1.25;
const HAZARD_RADIUS: f32 = 1.45;
const DASH_COOLDOWN_TICKS: u32 = 15;
const DT: f32 = 1.0 / 30.0;

#[derive(Debug, Clone)]
struct BotBody {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    hp: f32,
    dash_cd: u32,
    facing_cos: f32,
    facing_sin: f32,
    score: f32,
}

#[derive(Debug, Clone, Copy)]
struct Orb {
    x: f32,
    y: f32,
}

#[derive(Debug, Clone, Copy)]
struct Hazard {
    x: f32,
    y: f32,
    angle: f32,
    angular_vel: f32,
    orbit_radius: f32,
}

/// Real-time 2D multi-agent arena where bots collect energy orbs, dodge hazards, and manage dash cooldowns.
pub struct Arena2dEnv {
    spec: BotSpec,
    rng: ChaCha8Rng,
    tick: u32,
    bots: Vec<BotBody>,
    orbs: Vec<Orb>,
    hazards: Vec<Hazard>,
}

impl Default for Arena2dEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl Arena2dEnv {
    pub fn new() -> Self {
        let spec = BotSpec {
            obs_dim: 16,
            action_spec: ActionSpec::Hybrid {
                discrete_branches: vec![2],
                continuous_dim: 2,
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
            },
            action_labels: vec!["cruise".into(), "dash".into()],
            default_safe_action: DefaultSafeAction {
                discrete: vec![0],
                continuous: vec![0.0, 0.0],
            },
        };
        let mut env = Self {
            spec,
            rng: ChaCha8Rng::seed_from_u64(0),
            tick: 0,
            bots: Vec::with_capacity(NUM_AGENTS),
            orbs: Vec::with_capacity(NUM_ORBS),
            hazards: Vec::with_capacity(NUM_HAZARDS),
        };
        env.reset(0);
        env
    }

    pub fn scores(&self) -> [f32; NUM_AGENTS] {
        [
            self.bots[0].score,
            self.bots[1].score,
            self.bots[2].score,
            self.bots[3].score,
        ]
    }

    pub fn masks(&self) -> Vec<u8> {
        let mut masks = Vec::with_capacity(NUM_AGENTS * 2);
        for bot in &self.bots {
            masks.push(1);
            masks.push(u8::from(bot.dash_cd == 0));
        }
        masks
    }

    pub fn valid_random_action(&mut self, agent_idx: usize, rng: &mut ChaCha8Rng) -> (i32, [f32; 2]) {
        let can_dash = self.bots[agent_idx].dash_cd == 0;
        let disc = if can_dash && rng.gen_bool(0.15) { 1 } else { 0 };
        let ax: f32 = rng.gen_range(-1.0..=1.0);
        let ay: f32 = rng.gen_range(-1.0..=1.0);
        (disc, [ax, ay])
    }

    fn spawn_orb(&mut self) -> Orb {
        Orb {
            x: self.rng.gen_range(-8.5..=8.5),
            y: self.rng.gen_range(-8.5..=8.5),
        }
    }

    fn nearest_orb(&self, bot_idx: usize) -> (f32, f32, f32) {
        let b = &self.bots[bot_idx];
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;
        let mut best_dist = f32::MAX;
        for o in &self.orbs {
            let dx = o.x - b.x;
            let dy = o.y - b.y;
            let d = (dx * dx + dy * dy).sqrt();
            if d < best_dist {
                best_dist = d;
                best_dx = dx;
                best_dy = dy;
            }
        }
        (best_dx, best_dy, best_dist)
    }

    fn nearest_hazard(&self, bot_idx: usize) -> (f32, f32, f32) {
        let b = &self.bots[bot_idx];
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;
        let mut best_dist = f32::MAX;
        for h in &self.hazards {
            let dx = h.x - b.x;
            let dy = h.y - b.y;
            let d = (dx * dx + dy * dy).sqrt();
            if d < best_dist {
                best_dist = d;
                best_dx = dx;
                best_dy = dy;
            }
        }
        (best_dx, best_dy, best_dist)
    }

    fn nearest_other_bot(&self, bot_idx: usize) -> (f32, f32, f32) {
        let b = &self.bots[bot_idx];
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;
        let mut best_dist = f32::MAX;
        for (i, other) in self.bots.iter().enumerate() {
            if i == bot_idx {
                continue;
            }
            let dx = other.x - b.x;
            let dy = other.y - b.y;
            let d = (dx * dx + dy * dy).sqrt();
            if d < best_dist {
                best_dist = d;
                best_dx = dx;
                best_dy = dy;
            }
        }
        (best_dx, best_dy, best_dist)
    }

    pub fn build_observations(&self) -> Vec<f32> {
        let max_diag = 28.3f32;
        let mut obs = Vec::with_capacity(NUM_AGENTS * 16);
        let time_frac = (self.tick as f32) / (MAX_TICKS as f32);

        for i in 0..NUM_AGENTS {
            let b = &self.bots[i];
            let (odx, ody, odist) = self.nearest_orb(i);
            let (hdx, hdy, hdist) = self.nearest_hazard(i);
            let (bdx, bdy, bdist) = self.nearest_other_bot(i);

            obs.extend_from_slice(&[
                b.x / ARENA_HALF_EXTENT,
                b.y / ARENA_HALF_EXTENT,
                b.vx / 12.0,
                b.vy / 12.0,
                b.hp / 100.0,
                (b.dash_cd as f32) / (DASH_COOLDOWN_TICKS as f32),
                b.facing_cos,
                b.facing_sin,
                odx / (2.0 * ARENA_HALF_EXTENT),
                ody / (2.0 * ARENA_HALF_EXTENT),
                odist / max_diag,
                hdx / (2.0 * ARENA_HALF_EXTENT),
                hdy / (2.0 * ARENA_HALF_EXTENT),
                hdist / max_diag,
                bdx / (2.0 * ARENA_HALF_EXTENT),
                (bdy / (2.0 * ARENA_HALF_EXTENT)) * 0.5 + time_frac * 0.5 + bdist * 0.0,
            ]);
        }
        obs
    }

    fn snapshot(&self, rewards: Vec<f32>, truncated: u8) -> StepSnapshot {
        StepSnapshot {
            agent_ids: vec![0, 1, 2, 3],
            obs: self.build_observations(),
            masks: self.masks(),
            rewards,
            terminated: vec![0; NUM_AGENTS],
            truncated: vec![truncated; NUM_AGENTS],
        }
    }
}

impl BridgeGameEnv for Arena2dEnv {
    fn spec(&self) -> &BotSpec {
        &self.spec
    }

    fn reset(&mut self, seed: u64) -> StepSnapshot {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        self.tick = 0;

        let spawns = [(-6.0, -6.0), (6.0, -6.0), (-6.0, 6.0), (6.0, 6.0)];
        self.bots.clear();
        for (sx, sy) in spawns {
            self.bots.push(BotBody {
                x: sx + self.rng.gen_range(-1.0..=1.0),
                y: sy + self.rng.gen_range(-1.0..=1.0),
                vx: 0.0,
                vy: 0.0,
                hp: 100.0,
                dash_cd: 0,
                facing_cos: 1.0,
                facing_sin: 0.0,
                score: 0.0,
            });
        }

        self.orbs.clear();
        for _ in 0..NUM_ORBS {
            let orb = self.spawn_orb();
            self.orbs.push(orb);
        }

        self.hazards = vec![
            Hazard {
                x: 4.5,
                y: 0.0,
                angle: 0.0,
                angular_vel: 1.2,
                orbit_radius: 4.5,
            },
            Hazard {
                x: -4.5,
                y: 0.0,
                angle: std::f32::consts::PI,
                angular_vel: -1.0,
                orbit_radius: 4.5,
            },
        ];

        self.snapshot(vec![0.0; NUM_AGENTS], 0)
    }

    fn step(&mut self, discrete: &[i32], continuous: &[f32]) -> StepSnapshot {
        let prev_orb_dists: Vec<f32> = (0..NUM_AGENTS).map(|i| self.nearest_orb(i).2).collect();

        for h in &mut self.hazards {
            h.angle += h.angular_vel * DT;
            h.x = h.orbit_radius * h.angle.cos();
            h.y = h.orbit_radius * h.angle.sin();
        }

        let mut rewards = vec![0.0f32; NUM_AGENTS];

        for i in 0..NUM_AGENTS {
            let ax = continuous[i * 2].clamp(-1.0, 1.0);
            let ay = continuous[i * 2 + 1].clamp(-1.0, 1.0);
            let mag = (ax * ax + ay * ay).sqrt();
            let (dir_x, dir_y) = if mag > 1.0 {
                (ax / mag, ay / mag)
            } else {
                (ax, ay)
            };

            let wants_dash = discrete[i] == 1 && self.bots[i].dash_cd == 0;
            let speed = if wants_dash { 16.0 } else { 6.5 };
            if wants_dash {
                self.bots[i].dash_cd = DASH_COOLDOWN_TICKS;
            } else if self.bots[i].dash_cd > 0 {
                self.bots[i].dash_cd -= 1;
            }

            let bot = &mut self.bots[i];
            bot.vx = dir_x * speed;
            bot.vy = dir_y * speed;
            if mag > 0.05 {
                bot.facing_cos = dir_x / mag.max(1e-5);
                bot.facing_sin = dir_y / mag.max(1e-5);
            }

            let raw_x = bot.x + bot.vx * DT * 3.0;
            let raw_y = bot.y + bot.vy * DT * 3.0;
            let clamped_x = raw_x.clamp(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT);
            let clamped_y = raw_y.clamp(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT);
            if (raw_x - clamped_x).abs() > 1e-5 || (raw_y - clamped_y).abs() > 1e-5 {
                rewards[i] -= 0.02;
            }
            bot.x = clamped_x;
            bot.y = clamped_y;
        }

        // Resolve orb pickups and dense potential reward
        for o_idx in 0..NUM_ORBS {
            let mut collector: Option<usize> = None;
            let mut best_d = ORB_PICKUP_RADIUS;
            for (b_idx, b) in self.bots.iter().enumerate() {
                let dx = self.orbs[o_idx].x - b.x;
                let dy = self.orbs[o_idx].y - b.y;
                let d = (dx * dx + dy * dy).sqrt();
                if d < best_d {
                    best_d = d;
                    collector = Some(b_idx);
                }
            }
            if let Some(winner) = collector {
                rewards[winner] += 1.0;
                self.bots[winner].score += 1.0;
                self.orbs[o_idx] = self.spawn_orb();
            }
        }

        for i in 0..NUM_AGENTS {
            let (_, _, new_orb_dist) = self.nearest_orb(i);
            rewards[i] += 0.20 * (prev_orb_dists[i] - new_orb_dist);

            let (_, _, haz_dist) = self.nearest_hazard(i);
            if haz_dist < HAZARD_RADIUS {
                rewards[i] -= 0.40;
                self.bots[i].hp = (self.bots[i].hp - 4.0).max(0.0);
                self.bots[i].score -= 0.25;
            }
        }

        self.tick += 1;
        let truncated = u8::from(self.tick >= MAX_TICKS);
        self.snapshot(rewards, truncated)
    }
}
