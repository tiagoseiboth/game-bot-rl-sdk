#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cs2 {

constexpr float HALF_W = 16.0f;
constexpr float HALF_H = 12.0f;
constexpr float PLAYER_RADIUS = 0.45f;
constexpr float HIT_RADIUS = 1.0f;
constexpr float HS_RADIUS = 0.30f;

constexpr uint32_t COMBAT_OBS_DIM = 64;
constexpr uint32_t BUY_OBS_DIM = 24;

constexpr int MAX_ROUND_TICKS = 260;
constexpr int NUM_MATCH_ROUNDS = 6;
constexpr int BOMB_PLANT_TICKS = 20;
constexpr int BOMB_FUSE_TICKS = 140;
constexpr int DEFUSE_TICKS = 24;
constexpr int DEFUSE_KIT_TICKS = 14;

enum class CombatAction : int32_t {
    HoldOrMove = 0,
    Fire = 1,
    WalkSteady = 2,
    Reload = 3,
    ThrowSmoke = 4,
    ThrowFlash = 5,
    ThrowHe = 6,
    PlantOrDefuse = 7,
};

struct WallBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    const char* label = "";
};

struct RectF {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

struct WeaponStats {
    int id = 0;
    const char* name = "";
    float damage = 26.0f;
    float hs_mult = 2.5f;
    float armor_pen = 0.55f;
    int fire_cd = 4;
    int mag_size = 12;
    int reload_ticks = 24;
    float spread_still = 0.015f;
    float spread_move = 0.085f;
    float max_range = 26.0f;
    float speed_mult = 1.0f;
};

inline const std::array<WeaponStats, 5>& weapons() {
    static const std::array<WeaponStats, 5> kWeapons{{
        {0, "USP/Glock", 26.0f, 2.60f, 0.52f, 5, 12, 24, 0.015f, 0.085f, 26.0f, 1.05f},
        {1, "MP9/MAC10", 20.0f, 2.00f, 0.60f, 2, 30, 26, 0.032f, 0.060f, 20.0f, 1.02f},
        {2, "AK-47", 36.0f, 3.00f, 0.77f, 3, 30, 30, 0.010f, 0.145f, 32.0f, 0.92f},
        {3, "M4A4", 33.0f, 2.75f, 0.72f, 2, 30, 30, 0.010f, 0.125f, 32.0f, 0.95f},
        {4, "AWP", 112.0f, 2.50f, 0.97f, 18, 5, 38, 0.002f, 0.260f, 38.0f, 0.82f},
    }};
    return kWeapons;
}

inline const std::array<WallBox, 6>& map_walls() {
    static const std::array<WallBox, 6> kWalls{{
        {-5.5f, -1.8f, -3.2f, 1.8f, "PILLAR"},
        {-0.5f, -7.2f, 2.0f, -4.5f, "TETRIS"},
        {-0.5f, 4.5f, 2.2f, 7.2f, "STAIRS"},
        {4.6f, -1.8f, 7.2f, 1.8f, "TRIPLE"},
        {9.5f, 4.5f, 11.8f, 7.0f, "FIREBOX"},
        {9.5f, -7.0f, 11.8f, -4.5f, "TICKET"},
    }};
    return kWalls;
}

inline RectF bombsite_a() {
    return RectF{1.5f, -5.5f, 9.5f, 4.5f};
}

inline bool in_bombsite_a(float x, float y) {
    const RectF s = bombsite_a();
    return x >= s.x1 && x <= s.x2 && y >= s.y1 && y <= s.y2;
}

struct Operator {
    int id = 0;
    int team = 0; // 0 = T, 1 = CT
    bool alive = true;
    float x = 0.0f;
    float y = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float aim_x = 1.0f;
    float aim_y = 0.0f;
    float hp = 100.0f;
    float armor = 0.0f;
    int weapon_id = 0;
    int ammo = 12;
    int fire_cd = 0;
    int reload_ticks = 0;
    int util_cd = 0;
    int smokes = 0;
    int flashes = 0;
    int hes = 0;
    bool has_c4 = false;
    bool has_kit = false;
    bool walking = false;
    int flash_ticks = 0;
    float recoil_bloom = 0.0f;
    int plant_progress = 0;
    int defuse_progress = 0;
    int ai_wp_idx = 0;
};

struct SmokeCloud {
    float x = 0.0f;
    float y = 0.0f;
    float radius = 3.2f;
    int ttl = 180;
    int max_ttl = 180;
};

struct ActiveGrenade {
    int kind = 0; // 0=smoke, 1=flash, 2=he
    int owner_id = -1;
    int owner_team = 0;
    float x = 0.0f;
    float y = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    int fuse = 14;
    bool detonated = false;
};

struct BulletTracer {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    int team = 0;
    bool hit = false;
    bool headshot = false;
    int ttl = 3;
};

struct VisualPulse {
    float x = 0.0f;
    float y = 0.0f;
    float radius = 4.0f;
    int kind = 0; // 0=flash pop, 1=he blast, 2=c4 explosion/defuse
    int ttl = 8;
    int max_ttl = 8;
};

struct KillEvent {
    std::string text;
};

struct OperatorOverride {
    int agent_idx = -1;
    float move_x = 0.0f;
    float move_y = 0.0f;
    float aim_x = 0.0f;
    float aim_y = 0.0f;
    int32_t discrete_act = 0;
};

struct RoundStepResult {
    std::array<float, 4> rewards{{0.0f, 0.0f, 0.0f, 0.0f}};
    std::array<float, 4> dmg_dealt{{0.0f, 0.0f, 0.0f, 0.0f}};
    std::array<int, 4> kills{{0, 0, 0, 0}};
    std::array<int, 4> headshots{{0, 0, 0, 0}};
    bool round_over = false;
    int winner_team = -1; // 0=T, 1=CT
    int end_reason = 0;   // 1=elim, 2=bomb_exploded, 3=bomb_defused, 4=time_up
};

inline bool segment_hits_box(float x1, float y1, float x2, float y2, const WallBox& b, float* out_t = nullptr) {
    const float dx = x2 - x1;
    const float dy = y2 - y1;
    float tmin = 0.0f;
    float tmax = 1.0f;

    auto slab = [&](float p, float d, float min_v, float max_v) -> bool {
        if (std::abs(d) < 1e-6f) {
            return p >= min_v && p <= max_v;
        }
        float t1 = (min_v - p) / d;
        float t2 = (max_v - p) / d;
        if (t1 > t2) {
            std::swap(t1, t2);
        }
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        return tmin <= tmax;
    };

    if (!slab(x1, dx, b.x1, b.x2) || !slab(y1, dy, b.y1, b.y2)) {
        return false;
    }
    if (out_t != nullptr) {
        *out_t = tmin;
    }
    return tmin <= tmax && tmax >= 0.0f && tmin <= 1.0f;
}

inline bool segment_hits_circle(float x1, float y1, float x2, float y2, float cx, float cy, float r) {
    const float dx = x2 - x1;
    const float dy = y2 - y1;
    const float len_sq = dx * dx + dy * dy;
    if (len_sq < 1e-6f) {
        const float px = x1 - cx;
        const float py = y1 - cy;
        return (px * px + py * py) <= r * r;
    }
    const float t = std::clamp(((cx - x1) * dx + (cy - y1) * dy) / len_sq, 0.0f, 1.0f);
    const float nx = x1 + t * dx - cx;
    const float ny = y1 + t * dy - cy;
    return (nx * nx + ny * ny) <= r * r;
}

inline void resolve_wall_collision(float& x, float& y, float radius) {
    x = std::clamp(x, -HALF_W + radius, HALF_W - radius);
    y = std::clamp(y, -HALF_H + radius, HALF_H - radius);

    for (const auto& b : map_walls()) {
        const float cx = std::clamp(x, b.x1, b.x2);
        const float cy = std::clamp(y, b.y1, b.y2);
        const float dx = x - cx;
        const float dy = y - cy;
        const float d2 = dx * dx + dy * dy;
        if (d2 >= radius * radius) {
            continue;
        }
        if (d2 > 1e-6f) {
            const float d = std::sqrt(d2);
            const float push = radius - d;
            x += (dx / d) * push;
            y += (dy / d) * push;
        } else {
            const float dl = std::abs(x - b.x1);
            const float dr = std::abs(b.x2 - x);
            const float db = std::abs(y - b.y1);
            const float dt = std::abs(b.y2 - y);
            const float m = std::min(std::min(dl, dr), std::min(db, dt));
            if (m == dl) x = b.x1 - radius;
            else if (m == dr) x = b.x2 + radius;
            else if (m == db) y = b.y1 - radius;
            else y = b.y2 + radius;
        }
    }
    x = std::clamp(x, -HALF_W + radius, HALF_W - radius);
    y = std::clamp(y, -HALF_H + radius, HALF_H - radius);
}

class CS2Arena {
public:
    std::array<Operator, 4> ops{};
    std::vector<SmokeCloud> smokes;
    std::vector<ActiveGrenade> grenades;
    std::vector<BulletTracer> tracers;
    std::vector<VisualPulse> pulses;
    std::deque<KillEvent> kill_feed;

    int tick = 0;
    bool bomb_planted = false;
    bool bomb_exploded = false;
    bool bomb_defused = false;
    float bomb_x = 0.0f;
    float bomb_y = 0.0f;
    int bomb_fuse = BOMB_FUSE_TICKS;
    int round_number = 1;
    bool round_over = false;
    int winner_team = -1;

    void reset_round(
        uint64_t seed,
        const std::array<int, 4>& weapon_ids,
        const std::array<float, 4>& armors,
        const std::array<uint8_t, 4>& util_flags,
        int in_round = 1
    ) {
        rng_.seed(seed);
        tick = 0;
        round_number = in_round;
        bomb_planted = false;
        bomb_exploded = false;
        bomb_defused = false;
        bomb_x = 0.0f;
        bomb_y = 0.0f;
        bomb_fuse = BOMB_FUSE_TICKS;
        round_over = false;
        winner_team = -1;

        smokes.clear();
        grenades.clear();
        tracers.clear();
        pulses.clear();

        std::uniform_real_distribution<float> jit(-0.5f, 0.5f);
        const std::array<float, 4> sx{{-8.5f, -8.5f, 9.2f, 9.2f}};
        const std::array<float, 4> sy{{-4.5f, 4.5f, 3.2f, -3.2f}};

        for (int i = 0; i < 4; ++i) {
            Operator& op = ops[static_cast<size_t>(i)];
            op = Operator{};
            op.id = i;
            op.team = (i < 2) ? 0 : 1;
            op.alive = true;
            op.x = sx[static_cast<size_t>(i)] + jit(rng_);
            op.y = sy[static_cast<size_t>(i)] + jit(rng_);
            resolve_wall_collision(op.x, op.y, PLAYER_RADIUS);
            op.aim_x = (op.team == 0) ? 1.0f : -1.0f;
            op.aim_y = 0.0f;
            op.hp = 100.0f;
            op.armor = std::clamp(armors[static_cast<size_t>(i)], 0.0f, 100.0f);
            op.weapon_id = std::clamp(weapon_ids[static_cast<size_t>(i)], 0, 4);
            op.ammo = weapons()[static_cast<size_t>(op.weapon_id)].mag_size;
            const uint8_t flags = util_flags[static_cast<size_t>(i)];
            op.smokes = (flags & 1u) ? 1 : 0;
            op.flashes = (flags & 2u) ? 1 : 0;
            op.hes = (flags & 4u) ? 1 : 0;
            op.has_kit = (op.team == 1) && ((flags & 8u) != 0);
            op.has_c4 = (i == 0);
        }
    }

    bool has_los(float x1, float y1, float x2, float y2, bool check_smoke = true) const {
        for (const auto& b : map_walls()) {
            if (segment_hits_box(x1, y1, x2, y2, b, nullptr)) {
                return false;
            }
        }
        if (check_smoke) {
            for (const auto& s : smokes) {
                if (segment_hits_circle(x1, y1, x2, y2, s.x, s.y, s.radius)) {
                    return false;
                }
            }
        }
        return true;
    }

    float ray_distance(float x, float y, float dx, float dy, float max_dist) const {
        float best_t = 1.0f;
        const float x2 = x + dx * max_dist;
        const float y2 = y + dy * max_dist;
        if (std::abs(dx) > 1e-6f) {
            const float tx1 = (-HALF_W - x) / (dx * max_dist);
            const float tx2 = (HALF_W - x) / (dx * max_dist);
            if (tx1 > 0.0f) best_t = std::min(best_t, tx1);
            if (tx2 > 0.0f) best_t = std::min(best_t, tx2);
        }
        if (std::abs(dy) > 1e-6f) {
            const float ty1 = (-HALF_H - y) / (dy * max_dist);
            const float ty2 = (HALF_H - y) / (dy * max_dist);
            if (ty1 > 0.0f) best_t = std::min(best_t, ty1);
            if (ty2 > 0.0f) best_t = std::min(best_t, ty2);
        }
        for (const auto& b : map_walls()) {
            float t = 1.0f;
            if (segment_hits_box(x, y, x2, y2, b, &t)) {
                best_t = std::min(best_t, std::clamp(t, 0.0f, 1.0f));
            }
        }
        return best_t * max_dist;
    }

    std::array<uint8_t, 8> action_mask(int agent_idx) const {
        std::array<uint8_t, 8> m{{1, 0, 0, 0, 0, 0, 0, 0}};
        if (agent_idx < 0 || agent_idx >= 4) {
            return m;
        }
        const Operator& op = ops[static_cast<size_t>(agent_idx)];
        if (!op.alive || round_over) {
            return m;
        }
        const auto& wpn = weapons()[static_cast<size_t>(op.weapon_id)];
        m[1] = (op.ammo > 0 && op.reload_ticks == 0 && op.fire_cd == 0) ? 1 : 0;
        m[2] = 1;
        m[3] = (op.reload_ticks == 0 && op.ammo < wpn.mag_size) ? 1 : 0;
        m[4] = (op.smokes > 0 && op.util_cd == 0) ? 1 : 0;
        m[5] = (op.flashes > 0 && op.util_cd == 0) ? 1 : 0;
        m[6] = (op.hes > 0 && op.util_cd == 0) ? 1 : 0;
        if (op.team == 0) {
            m[7] = (!bomb_planted && !bomb_exploded && !bomb_defused && op.has_c4 &&
                    in_bombsite_a(op.x, op.y) && op.reload_ticks == 0)
                       ? 1
                       : 0;
        } else {
            const float dx = op.x - bomb_x;
            const float dy = op.y - bomb_y;
            m[7] = (bomb_planted && !bomb_exploded && !bomb_defused &&
                    (dx * dx + dy * dy) <= (2.4f * 2.4f) && op.reload_ticks == 0)
                       ? 1
                       : 0;
        }
        return m;
    }

    std::array<float, COMBAT_OBS_DIM> build_obs(int agent_idx) const {
        std::array<float, COMBAT_OBS_DIM> obs{};
        obs.fill(0.0f);
        if (agent_idx < 0 || agent_idx >= 4) {
            return obs;
        }
        const Operator& self = ops[static_cast<size_t>(agent_idx)];
        if (!self.alive) {
            obs[0] = 0.0f;
            obs[1] = static_cast<float>(self.team);
            return obs;
        }

        const auto& wpn = weapons()[static_cast<size_t>(self.weapon_id)];
        // Self state [0..17]
        obs[0] = 1.0f;
        obs[1] = static_cast<float>(self.team);
        obs[2] = self.x / HALF_W;
        obs[3] = self.y / HALF_H;
        obs[4] = self.vx / 8.0f;
        obs[5] = self.vy / 8.0f;
        obs[6] = self.aim_x;
        obs[7] = self.aim_y;
        obs[8] = self.hp / 100.0f;
        obs[9] = self.armor / 100.0f;
        obs[10] = static_cast<float>(self.weapon_id) / 4.0f;
        obs[11] = static_cast<float>(self.ammo) / static_cast<float>(std::max(1, wpn.mag_size));
        obs[12] = static_cast<float>(self.reload_ticks) / 40.0f;
        obs[13] = static_cast<float>(self.flash_ticks) / 40.0f;
        obs[14] = self.has_c4 ? 1.0f : (self.has_kit ? 1.0f : 0.0f);
        obs[15] = static_cast<float>(self.smokes);
        obs[16] = static_cast<float>(self.flashes);
        obs[17] = static_cast<float>(self.hes);

        // Bomb & objective navigation vector [18..25]
        float target_bx = 3.0f;
        float target_by = (self.id % 2 == 0) ? -2.6f : 2.6f;
        if (bomb_planted) {
            target_bx = bomb_x;
            target_by = bomb_y;
        } else if (self.team == 0 && self.x < -3.5f) {
            target_bx = -3.5f;
            target_by = (self.id % 2 == 0) ? -3.2f : 3.2f;
        } else if (self.team == 1) {
            target_bx = 8.0f;
            target_by = (self.id % 2 == 0) ? 2.8f : -2.8f;
        }
        const float ob_dx = target_bx - self.x;
        const float ob_dy = target_by - self.y;
        const float ob_d = std::max(0.01f, std::sqrt(ob_dx * ob_dx + ob_dy * ob_dy));
        obs[18] = bomb_planted ? 1.0f : 0.0f;
        obs[19] = ob_dx / ob_d;
        obs[20] = ob_dy / ob_d;
        obs[21] = in_bombsite_a(self.x, self.y) ? 1.0f : 0.0f;
        obs[22] = bomb_planted
                      ? (static_cast<float>(bomb_fuse) / static_cast<float>(BOMB_FUSE_TICKS))
                      : (1.0f - static_cast<float>(tick) / static_cast<float>(MAX_ROUND_TICKS));
        obs[23] = (self.team == 0)
                      ? (static_cast<float>(self.plant_progress) / static_cast<float>(BOMB_PLANT_TICKS))
                      : (static_cast<float>(self.defuse_progress) / static_cast<float>(DEFUSE_TICKS));
        obs[24] = std::min(1.0f, self.recoil_bloom / 0.25f);
        obs[25] = self.fire_cd == 0 ? 1.0f : 0.0f;

        // Ally [26..33]
        const int ally_idx = (agent_idx % 2 == 0) ? (agent_idx + 1) : (agent_idx - 1);
        const Operator& ally = ops[static_cast<size_t>(ally_idx)];
        obs[26] = ally.alive ? 1.0f : 0.0f;
        obs[27] = (ally.x - self.x) / (2.0f * HALF_W);
        obs[28] = (ally.y - self.y) / (2.0f * HALF_H);
        obs[29] = ally.hp / 100.0f;
        obs[30] = ally.has_c4 ? 1.0f : 0.0f;
        obs[31] = has_los(self.x, self.y, ally.x, ally.y, true) ? 1.0f : 0.0f;
        obs[32] = static_cast<float>(ally.plant_progress + ally.defuse_progress) / 35.0f;
        obs[33] = static_cast<float>(ally.flash_ticks) / 40.0f;

        // 2 Enemies sorted by distance [34..49] (8 floats each)
        std::array<int, 2> e_ids = (self.team == 0) ? std::array<int, 2>{2, 3} : std::array<int, 2>{0, 1};
        auto dist_sq_fn = [&](int idx) -> float {
            const auto& e = ops[static_cast<size_t>(idx)];
            if (!e.alive) return 1e9f;
            const float dx = e.x - self.x;
            const float dy = e.y - self.y;
            return dx * dx + dy * dy;
        };
        if (dist_sq_fn(e_ids[1]) < dist_sq_fn(e_ids[0])) {
            std::swap(e_ids[0], e_ids[1]);
        }

        const bool blind = self.flash_ticks > 10;
        for (size_t k = 0; k < 2; ++k) {
            const Operator& e = ops[static_cast<size_t>(e_ids[k])];
            const size_t base = 34 + k * 8;
            if (!e.alive) {
                continue;
            }
            const float dx = e.x - self.x;
            const float dy = e.y - self.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const bool vis = !blind && has_los(self.x, self.y, e.x, e.y, true);
            const float spd = std::sqrt(e.vx * e.vx + e.vy * e.vy);
            const bool audible = !e.walking && spd > 2.2f && dist <= 10.5f;
            obs[base + 0] = 1.0f;
            obs[base + 1] = (vis || audible) ? 1.0f : 0.0f;
            if (vis || audible) {
                const float inv_d = 1.0f / std::max(0.01f, dist);
                const float ux = dx * inv_d;
                const float uy = dy * inv_d;
                obs[base + 2] = ux;
                obs[base + 3] = uy;
                obs[base + 4] = dist / 40.0f;
                obs[base + 5] = vis ? (e.hp / 100.0f) : 0.5f;
                obs[base + 6] = vis ? 1.0f : 0.0f;
                obs[base + 7] = self.aim_x * ux + self.aim_y * uy;
            }
        }

        // 8 Cover rays + nearest smoke [50..63]
        for (int r = 0; r < 8; ++r) {
            const float ang = static_cast<float>(r) * 0.78539816f;
            obs[static_cast<size_t>(50 + r)] =
                ray_distance(self.x, self.y, std::cos(ang), std::sin(ang), 14.0f) / 14.0f;
        }
        if (!smokes.empty()) {
            obs[58] = 1.0f;
            obs[59] = (smokes[0].x - self.x) / (2.0f * HALF_W);
            obs[60] = (smokes[0].y - self.y) / (2.0f * HALF_H);
        }
        if (!grenades.empty()) {
            obs[61] = 1.0f;
            obs[62] = (grenades[0].x - self.x) / (2.0f * HALF_W);
            obs[63] = (grenades[0].y - self.y) / (2.0f * HALF_H);
        }
        return obs;
    }

    void compute_scripted_action(int agent_idx, int32_t& out_disc, std::array<float, 4>& out_cont) const {
        out_disc = 0;
        out_cont = {{0.0f, 0.0f, 1.0f, 0.0f}};
        const Operator& self = ops[static_cast<size_t>(agent_idx)];
        if (!self.alive || round_over) {
            return;
        }
        const auto mask = action_mask(agent_idx);

        // Find nearest visible enemy
        int best_enemy = -1;
        float best_dist = 1e9f;
        const int start_e = (self.team == 0) ? 2 : 0;
        for (int i = start_e; i < start_e + 2; ++i) {
            const auto& e = ops[static_cast<size_t>(i)];
            if (!e.alive) continue;
            const float dx = e.x - self.x;
            const float dy = e.y - self.y;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (self.flash_ticks <= 10 && has_los(self.x, self.y, e.x, e.y, true) && d < best_dist) {
                best_dist = d;
                best_enemy = i;
            }
        }

        // Waypoint navigation along clear lanes around PILLAR & TRIPLE
        float tx = 3.0f;
        float ty = -2.6f;
        if (self.team == 0) {
            if (!bomb_planted) {
                if (self.id == 0) {
                    if (self.x < -3.5f) { tx = -3.5f; ty = -3.2f; }
                    else { tx = 3.0f; ty = -2.6f; }
                } else {
                    if (self.x < -3.5f) { tx = -3.5f; ty = 3.2f; }
                    else { tx = 3.0f; ty = 2.6f; }
                }
            } else {
                tx = std::clamp(bomb_x - 1.8f, -1.0f, 9.0f);
                ty = (self.id == 0) ? -2.8f : 2.8f;
            }
        } else {
            if (bomb_planted) {
                if (self.x > 7.2f && std::abs(self.y) < 2.2f) {
                    tx = 7.4f;
                    ty = (self.y >= 0.0f) ? 2.8f : -2.8f;
                } else {
                    tx = bomb_x;
                    ty = bomb_y;
                }
            } else {
                tx = 8.0f;
                ty = (self.id == 2) ? 2.8f : -2.8f;
            }
        }

        const float dx_t = tx - self.x;
        const float dy_t = ty - self.y;
        const float dist_t = std::sqrt(dx_t * dx_t + dy_t * dy_t);
        if (dist_t > 0.6f) {
            out_cont[0] = std::clamp(dx_t / dist_t, -1.0f, 1.0f);
            out_cont[1] = std::clamp(dy_t / dist_t, -1.0f, 1.0f);
        }

        if (best_enemy >= 0) {
            const auto& e = ops[static_cast<size_t>(best_enemy)];
            const float ex = e.x - self.x;
            const float ey = e.y - self.y;
            const float base_ang = std::atan2(ey, ex);
            const float jitter = 0.14f * std::sin(static_cast<float>(tick) * 1.7f + static_cast<float>(agent_idx));
            out_cont[2] = std::cos(base_ang + jitter);
            out_cont[3] = std::sin(base_ang + jitter);
            // Counter-strafe / pause to shoot cleanly when rifle/awp
            if ((self.weapon_id == 2 || self.weapon_id == 3 || self.weapon_id == 4) && best_dist < 22.0f) {
                out_cont[0] = 0.0f;
                out_cont[1] = 0.0f;
            }
            if (mask[1] == 1 && ((tick + agent_idx) % 3 == 0)) {
                out_disc = static_cast<int32_t>(CombatAction::Fire);
            }
            return;
        } else if (dist_t > 0.4f) {
            out_cont[2] = out_cont[0];
            out_cont[3] = out_cont[1];
        } else {
            out_cont[2] = (self.team == 0) ? 1.0f : -1.0f;
            out_cont[3] = 0.0f;
        }

        if (self.ammo <= 2 && mask[3] == 1) {
            out_disc = static_cast<int32_t>(CombatAction::Reload);
            return;
        }
        if (mask[7] == 1 && best_enemy < 0) {
            out_disc = static_cast<int32_t>(CombatAction::PlantOrDefuse);
            out_cont[0] = 0.0f;
            out_cont[1] = 0.0f;
            return;
        }
        if (self.team == 0 && !bomb_planted && self.x > -3.0f && self.x < 3.0f && mask[4] == 1) {
            out_disc = static_cast<int32_t>(CombatAction::ThrowSmoke);
            out_cont[2] = 0.9f;
            out_cont[3] = (self.id == 0) ? 0.25f : -0.25f;
            return;
        }
        if (best_enemy < 0 && mask[5] == 1 && std::abs(self.x - 2.0f) < 5.0f) {
            out_disc = static_cast<int32_t>(CombatAction::ThrowFlash);
            out_cont[2] = (self.team == 0) ? 1.0f : -1.0f;
            out_cont[3] = 0.0f;
            return;
        }
    }

    bool throw_tactical_flash_on_site() {
        if (round_over) return false;
        ActiveGrenade g;
        g.kind = 1;
        g.owner_id = -1;
        g.owner_team = 0;
        g.x = 5.0f;
        g.y = 0.2f;
        g.vx = 0.0f;
        g.vy = 0.0f;
        g.fuse = 2;
        grenades.push_back(g);
        return true;
    }

    bool drop_tactical_smoke_on_site() {
        if (round_over) return false;
        SmokeCloud s;
        s.x = 3.2f;
        s.y = -0.4f;
        s.radius = 3.2f;
        s.ttl = 180;
        s.max_ttl = 180;
        smokes.push_back(s);
        return true;
    }

    RoundStepResult step_all(
        const std::array<int32_t, 4>& raw_disc,
        const std::array<std::array<float, 4>, 4>& raw_cont,
        const OperatorOverride* human_ovr = nullptr
    ) {
        RoundStepResult res;
        if (round_over) {
            res.round_over = true;
            res.winner_team = winner_team;
            return res;
        }

        // Age visuals
        for (auto& tr : tracers) tr.ttl -= 1;
        tracers.erase(
            std::remove_if(tracers.begin(), tracers.end(), [](const BulletTracer& t) { return t.ttl <= 0; }),
            tracers.end());
        for (auto& pu : pulses) pu.ttl -= 1;
        pulses.erase(
            std::remove_if(pulses.begin(), pulses.end(), [](const VisualPulse& p) { return p.ttl <= 0; }),
            pulses.end());
        for (auto& sm : smokes) sm.ttl -= 1;
        smokes.erase(
            std::remove_if(smokes.begin(), smokes.end(), [](const SmokeCloud& s) { return s.ttl <= 0; }),
            smokes.end());

        std::array<int32_t, 4> actions = raw_disc;
        std::array<std::array<float, 4>, 4> conts = raw_cont;
        if (human_ovr != nullptr && human_ovr->agent_idx >= 0 && human_ovr->agent_idx < 4) {
            const size_t hi = static_cast<size_t>(human_ovr->agent_idx);
            if (ops[hi].alive) {
                actions[hi] = human_ovr->discrete_act;
                conts[hi][0] = human_ovr->move_x;
                conts[hi][1] = human_ovr->move_y;
                conts[hi][2] = human_ovr->aim_x;
                conts[hi][3] = human_ovr->aim_y;
            }
        }

        const float dt = 0.05f;
        std::array<float, 4> prev_obj_dist{};
        for (int i = 0; i < 4; ++i) {
            const Operator& op = ops[static_cast<size_t>(i)];
            float ox = 3.0f;
            float oy = (i % 2 == 0) ? -2.6f : 2.6f;
            if (bomb_planted) {
                ox = bomb_x;
                oy = bomb_y;
            } else if (op.team == 0 && op.x < -3.5f) {
                ox = -3.5f;
                oy = (i % 2 == 0) ? -3.2f : 3.2f;
            } else if (op.team == 1) {
                ox = 8.0f;
                oy = (i % 2 == 0) ? 2.8f : -2.8f;
            }
            prev_obj_dist[static_cast<size_t>(i)] = std::hypot(ox - op.x, oy - op.y);
        }

        // 1. Movement, aim, reload, plant/defuse & shooting
        for (int i = 0; i < 4; ++i) {
            Operator& op = ops[static_cast<size_t>(i)];
            if (!op.alive) {
                continue;
            }
            const auto mask = action_mask(i);
            const int32_t act = (actions[static_cast<size_t>(i)] >= 0 &&
                                 actions[static_cast<size_t>(i)] < 8 &&
                                 mask[static_cast<size_t>(actions[static_cast<size_t>(i)])] == 1)
                                    ? actions[static_cast<size_t>(i)]
                                    : 0;

            float mx = std::clamp(conts[static_cast<size_t>(i)][0], -1.0f, 1.0f);
            float my = std::clamp(conts[static_cast<size_t>(i)][1], -1.0f, 1.0f);
            const float mmag = std::sqrt(mx * mx + my * my);
            if (mmag > 1.0f) {
                mx /= mmag;
                my /= mmag;
            }

            float ax = std::clamp(conts[static_cast<size_t>(i)][2], -1.0f, 1.0f);
            float ay = std::clamp(conts[static_cast<size_t>(i)][3], -1.0f, 1.0f);
            const float amag = std::sqrt(ax * ax + ay * ay);
            if (amag > 0.05f) {
                op.aim_x = ax / amag;
                op.aim_y = ay / amag;
            } else if (mmag > 0.05f) {
                op.aim_x = mx / mmag;
                op.aim_y = my / mmag;
            }

            const auto& wpn = weapons()[static_cast<size_t>(op.weapon_id)];
            op.walking = (act == static_cast<int32_t>(CombatAction::WalkSteady));
            const bool channeling = (act == static_cast<int32_t>(CombatAction::PlantOrDefuse));
            const float base_spd = channeling ? 0.5f : (op.walking ? 4.0f : 7.5f * wpn.speed_mult);
            op.vx = mx * base_spd;
            op.vy = my * base_spd;
            op.x += op.vx * dt;
            op.y += op.vy * dt;
            resolve_wall_collision(op.x, op.y, PLAYER_RADIUS);

            if (act != static_cast<int32_t>(CombatAction::PlantOrDefuse)) {
                op.plant_progress = 0;
                op.defuse_progress = 0;
            }

            if (act == static_cast<int32_t>(CombatAction::Reload)) {
                op.reload_ticks = wpn.reload_ticks;
                op.recoil_bloom = 0.0f;
            } else if (act == static_cast<int32_t>(CombatAction::ThrowSmoke) ||
                       act == static_cast<int32_t>(CombatAction::ThrowFlash) ||
                       act == static_cast<int32_t>(CombatAction::ThrowHe)) {
                ActiveGrenade g;
                g.kind = (act == 4) ? 0 : (act == 5 ? 1 : 2);
                g.owner_id = i;
                g.owner_team = op.team;
                g.x = op.x + op.aim_x * 0.6f;
                g.y = op.y + op.aim_y * 0.6f;
                g.vx = op.aim_x * 11.0f;
                g.vy = op.aim_y * 11.0f;
                g.fuse = (g.kind == 0) ? 14 : (g.kind == 1 ? 14 : 18);
                grenades.push_back(g);
                if (g.kind == 0) op.smokes -= 1;
                else if (g.kind == 1) op.flashes -= 1;
                else op.hes -= 1;
                op.util_cd = 10;
                res.rewards[static_cast<size_t>(i)] += 0.08f;
            } else if (act == static_cast<int32_t>(CombatAction::PlantOrDefuse)) {
                if (op.team == 0) {
                    op.plant_progress += 1;
                    res.rewards[static_cast<size_t>(i)] += 0.18f;
                    if (op.plant_progress >= BOMB_PLANT_TICKS) {
                        bomb_planted = true;
                        bomb_x = op.x;
                        bomb_y = op.y;
                        bomb_fuse = BOMB_FUSE_TICKS;
                        op.has_c4 = false;
                        op.plant_progress = 0;
                        res.rewards[0] += 4.0f;
                        res.rewards[1] += 4.0f;
                        push_kill_feed("C4 PLANTADA no Bombsite A!");
                    }
                } else {
                    op.defuse_progress += 1;
                    res.rewards[static_cast<size_t>(i)] += 0.22f;
                    const int needed = op.has_kit ? DEFUSE_KIT_TICKS : DEFUSE_TICKS;
                    if (op.defuse_progress >= needed) {
                        bomb_defused = true;
                        res.round_over = true;
                        res.winner_team = 1;
                        res.end_reason = 3;
                        res.rewards[2] += 5.0f;
                        res.rewards[3] += 5.0f;
                        res.rewards[0] -= 3.0f;
                        res.rewards[1] -= 3.0f;
                        push_kill_feed("C4 DESARMADA pelos CTs!");
                    }
                }
            } else if (act == static_cast<int32_t>(CombatAction::Fire)) {
                bool any_vis = false;
                const int est = (op.team == 0) ? 2 : 0;
                for (int ei = est; ei < est + 2; ++ei) {
                    if (ops[static_cast<size_t>(ei)].alive && has_los(op.x, op.y, ops[static_cast<size_t>(ei)].x, ops[static_cast<size_t>(ei)].y, true)) {
                        any_vis = true;
                        break;
                    }
                }
                if (!any_vis) {
                    res.rewards[static_cast<size_t>(i)] -= 0.02f;
                }
                fire_weapon(i, res);
            }
        }

        // 2. Active grenades flight + detonation
        update_grenades(res);

        // 3. Timers & cooldowns
        for (auto& op : ops) {
            if (!op.alive) continue;
            if (op.fire_cd > 0) op.fire_cd -= 1;
            if (op.util_cd > 0) op.util_cd -= 1;
            if (op.flash_ticks > 0) op.flash_ticks -= 1;
            if (op.reload_ticks > 0) {
                op.reload_ticks -= 1;
                if (op.reload_ticks == 0) {
                    op.ammo = weapons()[static_cast<size_t>(op.weapon_id)].mag_size;
                }
            }
            op.recoil_bloom = std::max(0.0f, op.recoil_bloom - 0.015f);
        }

        // 4. Objective shaping & bomb fuse
        if (!res.round_over) {
            if (bomb_planted) {
                bomb_fuse -= 1;
                if (bomb_fuse <= 0) {
                    bomb_exploded = true;
                    res.round_over = true;
                    res.winner_team = 0;
                    res.end_reason = 2;
                    res.rewards[0] += 4.5f;
                    res.rewards[1] += 4.5f;
                    res.rewards[2] -= 3.0f;
                    res.rewards[3] -= 3.0f;
                    pulses.push_back(VisualPulse{bomb_x, bomb_y, 7.0f, 2, 14, 14});
                    push_kill_feed("C4 DETONOU no Bombsite A!");
                }
            }
        }

        if (!res.round_over) {
            const int t_alive = (ops[0].alive ? 1 : 0) + (ops[1].alive ? 1 : 0);
            const int ct_alive = (ops[2].alive ? 1 : 0) + (ops[3].alive ? 1 : 0);
            if (ct_alive == 0 && t_alive > 0) {
                res.round_over = true;
                res.winner_team = 0;
                res.end_reason = 1;
                res.rewards[0] += 3.5f;
                res.rewards[1] += 3.5f;
                res.rewards[2] -= 2.5f;
                res.rewards[3] -= 2.5f;
            } else if (t_alive == 0 && !bomb_planted) {
                res.round_over = true;
                res.winner_team = 1;
                res.end_reason = 1;
                res.rewards[2] += 3.5f;
                res.rewards[3] += 3.5f;
                res.rewards[0] -= 2.5f;
                res.rewards[1] -= 2.5f;
            } else if (tick + 1 >= MAX_ROUND_TICKS && !bomb_planted) {
                res.round_over = true;
                res.winner_team = 1;
                res.end_reason = 4;
                res.rewards[2] += 2.5f;
                res.rewards[3] += 2.5f;
                res.rewards[0] -= 2.0f;
                res.rewards[1] -= 2.0f;
                push_kill_feed("Tempo esgotado — vitoria CT!");
            }
        }

        // Dense objective progress + crosshair alignment shaping
        for (int i = 0; i < 4; ++i) {
            const Operator& op = ops[static_cast<size_t>(i)];
            if (!op.alive) continue;

            float ox = 3.0f;
            float oy = (i % 2 == 0) ? -2.6f : 2.6f;
            if (bomb_planted) {
                ox = bomb_x;
                oy = bomb_y;
            } else if (op.team == 0 && op.x < -3.5f) {
                ox = -3.5f;
                oy = (i % 2 == 0) ? -3.2f : 3.2f;
            } else if (op.team == 1) {
                ox = 8.0f;
                oy = (i % 2 == 0) ? 2.8f : -2.8f;
            }
            const float cur_d = std::hypot(ox - op.x, oy - op.y);
            if (cur_d > 1.2f) {
                res.rewards[static_cast<size_t>(i)] += 0.07f * (prev_obj_dist[static_cast<size_t>(i)] - cur_d);
            }

            if (op.flash_ticks <= 10) {
                float best_dot = -1.0f;
                const int estart = (op.team == 0) ? 2 : 0;
                for (int e_i = estart; e_i < estart + 2; ++e_i) {
                    const auto& e = ops[static_cast<size_t>(e_i)];
                    if (!e.alive || !has_los(op.x, op.y, e.x, e.y, true)) continue;
                    const float ex = e.x - op.x;
                    const float ey = e.y - op.y;
                    const float ed = std::max(0.01f, std::sqrt(ex * ex + ey * ey));
                    const float dot = op.aim_x * (ex / ed) + op.aim_y * (ey / ed);
                    best_dot = std::max(best_dot, dot);
                }
                if (best_dot > -1.0f) {
                    res.rewards[static_cast<size_t>(i)] += 0.04f * best_dot;
                    if (actions[static_cast<size_t>(i)] == static_cast<int32_t>(CombatAction::Fire) && best_dot > 0.80f) {
                        res.rewards[static_cast<size_t>(i)] += 0.10f;
                        const float spd = std::sqrt(op.vx * op.vx + op.vy * op.vy);
                        if (spd < 1.8f) {
                            res.rewards[static_cast<size_t>(i)] += 0.03f;
                        }
                    }
                }
            }
            res.rewards[static_cast<size_t>(i)] -= 0.001f;
        }

        tick += 1;
        round_over = res.round_over;
        winner_team = res.winner_team;
        return res;
    }

    void push_kill_feed(const std::string& msg) {
        kill_feed.push_front(KillEvent{msg});
        while (kill_feed.size() > 6) {
            kill_feed.pop_back();
        }
    }

private:
    void fire_weapon(int shooter_idx, RoundStepResult& res) {
        Operator& op = ops[static_cast<size_t>(shooter_idx)];
        const auto& wpn = weapons()[static_cast<size_t>(op.weapon_id)];
        op.ammo -= 1;
        op.fire_cd = wpn.fire_cd;

        const float speed = std::sqrt(op.vx * op.vx + op.vy * op.vy);
        const float move_frac = std::clamp(speed / 6.0f, 0.0f, 1.0f);
        const float flash_pen = (op.flash_ticks > 8) ? 0.25f : 0.0f;
        const float spread = wpn.spread_still + (wpn.spread_move - wpn.spread_still) * move_frac + op.recoil_bloom + flash_pen;
        op.recoil_bloom = std::min(0.22f, op.recoil_bloom + 0.035f);

        std::normal_distribution<float> n_spread(0.0f, std::max(0.001f, spread));
        const float ang = std::atan2(op.aim_y, op.aim_x) + n_spread(rng_);
        const float dir_x = std::cos(ang);
        const float dir_y = std::sin(ang);

        const float wall_dist = ray_distance(op.x, op.y, dir_x, dir_y, wpn.max_range);
        int hit_op = -1;
        float best_dist = wall_dist;

        const int enemy_start = (op.team == 0) ? 2 : 0;
        for (int e_i = enemy_start; e_i < enemy_start + 2; ++e_i) {
            const Operator& tgt = ops[static_cast<size_t>(e_i)];
            if (!tgt.alive) continue;
            const float tx = tgt.x - op.x;
            const float ty = tgt.y - op.y;
            const float proj = tx * dir_x + ty * dir_y;
            if (proj <= 0.0f || proj > best_dist) continue;
            const float perp_sq = (tx * tx + ty * ty) - proj * proj;
            if (perp_sq <= HIT_RADIUS * HIT_RADIUS) {
                best_dist = proj;
                hit_op = e_i;
            }
        }

        bool hit_flag = false;
        bool hs_flag = false;
        if (hit_op >= 0) {
            Operator& tgt = ops[static_cast<size_t>(hit_op)];
            const float tx = tgt.x - op.x;
            const float ty = tgt.y - op.y;
            const float proj = tx * dir_x + ty * dir_y;
            const float perp = std::sqrt(std::max(0.0f, (tx * tx + ty * ty) - proj * proj));
            // Center-aligned shots with low spread score headshots
            hs_flag = (perp <= HS_RADIUS) && (spread < 0.09f);
            float dmg = wpn.damage * (hs_flag ? wpn.hs_mult : 1.0f);
            if (tgt.armor > 0.0f) {
                const float absorbed = dmg * (1.0f - wpn.armor_pen) * 0.5f;
                tgt.armor = std::max(0.0f, tgt.armor - absorbed);
                dmg *= wpn.armor_pen;
            }
            const float actual = std::min(tgt.hp, dmg);
            tgt.hp -= actual;
            hit_flag = true;
            res.dmg_dealt[static_cast<size_t>(shooter_idx)] += actual;
            res.rewards[static_cast<size_t>(shooter_idx)] += actual * (hs_flag ? 0.055f : 0.040f);
            res.rewards[static_cast<size_t>(hit_op)] -= actual * 0.015f;

            if (tgt.hp <= 0.0f) {
                tgt.alive = false;
                res.kills[static_cast<size_t>(shooter_idx)] += 1;
                if (hs_flag) {
                    res.headshots[static_cast<size_t>(shooter_idx)] += 1;
                }
                res.rewards[static_cast<size_t>(shooter_idx)] += 2.5f;
                const char* s_prefix = (op.team == 0) ? "T" : "CT";
                const char* t_prefix = (tgt.team == 0) ? "T" : "CT";
                char buf[96];
                std::snprintf(
                    buf,
                    sizeof(buf),
                    "%s%d [%s%s] %s%d",
                    s_prefix,
                    (op.id % 2) + 1,
                    wpn.name,
                    hs_flag ? " HS" : "",
                    t_prefix,
                    (tgt.id % 2) + 1);
                push_kill_feed(buf);
                if (tgt.has_c4) {
                    tgt.has_c4 = false;
                    // Drop C4 to surviving teammate automatically for 2v2 fluidity
                    const int mate = (tgt.id == 0) ? 1 : 0;
                    if (ops[static_cast<size_t>(mate)].alive) {
                        ops[static_cast<size_t>(mate)].has_c4 = true;
                    }
                }
            }
        }

        tracers.push_back(BulletTracer{
            op.x,
            op.y,
            op.x + dir_x * best_dist,
            op.y + dir_y * best_dist,
            op.team,
            hit_flag,
            hs_flag,
            3,
        });
    }

    void update_grenades(RoundStepResult& res) {
        const float dt = 0.05f;
        for (auto& g : grenades) {
            if (g.detonated) continue;
            const float nx = g.x + g.vx * dt;
            const float ny = g.y + g.vy * dt;
            bool bounced = false;
            if (std::abs(nx) > HALF_W - 0.3f) { g.vx = -g.vx * 0.6f; bounced = true; }
            if (std::abs(ny) > HALF_H - 0.3f) { g.vy = -g.vy * 0.6f; bounced = true; }
            for (const auto& b : map_walls()) {
                if (nx >= b.x1 && nx <= b.x2 && ny >= b.y1 && ny <= b.y2) {
                    g.vx = -g.vx * 0.5f;
                    g.vy = -g.vy * 0.5f;
                    bounced = true;
                    break;
                }
            }
            if (!bounced) {
                g.x = nx;
                g.y = ny;
            }
            g.vx *= 0.92f;
            g.vy *= 0.92f;
            g.fuse -= 1;

            if (g.fuse <= 0) {
                g.detonated = true;
                if (g.kind == 0) {
                    smokes.push_back(SmokeCloud{g.x, g.y, 3.2f, 180, 180});
                } else if (g.kind == 1) {
                    pulses.push_back(VisualPulse{g.x, g.y, 5.5f, 0, 8, 8});
                    for (int i = 0; i < 4; ++i) {
                        Operator& op = ops[static_cast<size_t>(i)];
                        if (!op.alive) continue;
                        const float dx = g.x - op.x;
                        const float dy = g.y - op.y;
                        const float dist = std::sqrt(dx * dx + dy * dy);
                        if (dist <= 12.0f && has_los(op.x, op.y, g.x, g.y, false)) {
                            const float dot = (dx * op.aim_x + dy * op.aim_y) / std::max(0.01f, dist);
                            const int ticks = (dot > 0.1f) ? 38 : 16;
                            op.flash_ticks = std::max(op.flash_ticks, ticks);
                            if (g.owner_id >= 0 && g.owner_id < 4 && op.team != g.owner_team) {
                                res.rewards[static_cast<size_t>(g.owner_id)] += 0.45f;
                            }
                        }
                    }
                } else if (g.kind == 2) {
                    pulses.push_back(VisualPulse{g.x, g.y, 4.2f, 1, 10, 10});
                    for (int i = 0; i < 4; ++i) {
                        Operator& op = ops[static_cast<size_t>(i)];
                        if (!op.alive) continue;
                        const float dx = op.x - g.x;
                        const float dy = op.y - g.y;
                        const float dist = std::sqrt(dx * dx + dy * dy);
                        if (dist <= 4.5f) {
                            const float dmg = 58.0f * (1.0f - dist / 4.8f);
                            const float actual = std::min(op.hp, dmg);
                            op.hp -= actual;
                            if (g.owner_id >= 0 && g.owner_id < 4 && op.team != g.owner_team) {
                                res.dmg_dealt[static_cast<size_t>(g.owner_id)] += actual;
                                res.rewards[static_cast<size_t>(g.owner_id)] += actual * 0.025f;
                            }
                            if (op.hp <= 0.0f) {
                                op.alive = false;
                                if (g.owner_id >= 0 && g.owner_id < 4 && op.team != g.owner_team) {
                                    res.kills[static_cast<size_t>(g.owner_id)] += 1;
                                    res.rewards[static_cast<size_t>(g.owner_id)] += 1.8f;
                                }
                                push_kill_feed("HE Grenade elim!");
                            }
                        }
                    }
                }
            }
        }
        grenades.erase(
            std::remove_if(grenades.begin(), grenades.end(), [](const ActiveGrenade& g) { return g.detonated; }),
            grenades.end());
    }

    std::mt19937_64 rng_{0};
};

struct BuyTier {
    int id = 0;
    const char* name = "";
    int cost = 0;
    int t_weapon = 0;
    int ct_weapon = 0;
    float armor = 0.0f;
    uint8_t util_flags = 0; // bit0=smoke, bit1=flash, bit2=he, bit3=kit(CT)
};

inline const std::array<BuyTier, 6>& buy_tiers() {
    static const std::array<BuyTier, 6> kTiers{{
        {0, "Eco Save ($0)", 0, 0, 0, 0.0f, 0u},
        {1, "Pistol + Armor ($1000)", 1000, 0, 0, 100.0f, 2u},
        {2, "SMG Force ($2200)", 2200, 1, 1, 100.0f, 3u},
        {3, "Rifle Half ($3100)", 3100, 2, 3, 50.0f, 0u},
        {4, "Full Buy ($4400)", 4400, 2, 3, 100.0f, 15u},
        {5, "AWP + Kit ($5400)", 5400, 4, 4, 100.0f, 11u},
    }};
    return kTiers;
}

class CS2EconomyState {
public:
    int round = 1;
    int score_t = 0;
    int score_ct = 0;
    int controlled_team = 0;
    int money_t = 800;
    int money_ct = 800;
    int loss_streak_t = 0;
    int loss_streak_ct = 0;
    std::array<int, 4> loadout_weapons{{0, 0, 0, 0}};
    std::array<float, 4> loadout_armors{{0.0f, 0.0f, 0.0f, 0.0f}};
    std::array<uint8_t, 4> loadout_utils{{0u, 0u, 0u, 0u}};
    int last_chosen_tier = 0;

    void reset(uint64_t seed, int in_team) {
        (void)seed;
        round = 1;
        score_t = 0;
        score_ct = 0;
        controlled_team = std::clamp(in_team, 0, 1);
        money_t = 800;
        money_ct = 800;
        loss_streak_t = 0;
        loss_streak_ct = 0;
        loadout_weapons = {{0, 0, 0, 0}};
        loadout_armors = {{0.0f, 0.0f, 0.0f, 0.0f}};
        loadout_utils = {{0u, 0u, 0u, 0u}};
        last_chosen_tier = 0;
    }

    int active_money() const noexcept {
        return (controlled_team == 0) ? money_t : money_ct;
    }

    std::array<uint8_t, 6> action_mask() const {
        std::array<uint8_t, 6> m{{1, 0, 0, 0, 0, 0}};
        const int budget = active_money();
        for (size_t i = 1; i < 6; ++i) {
            if (round == 1 && buy_tiers()[i].cost > budget) {
                m[i] = 0;
            } else {
                m[i] = (budget >= buy_tiers()[i].cost) ? 1 : 0;
            }
        }
        return m;
    }

    std::array<float, BUY_OBS_DIM> build_obs() const {
        std::array<float, BUY_OBS_DIM> obs{};
        obs.fill(0.0f);
        const int budget = active_money();
        const int opp_money = (controlled_team == 0) ? money_ct : money_t;
        obs[0] = static_cast<float>(round) / static_cast<float>(NUM_MATCH_ROUNDS);
        obs[1] = static_cast<float>(controlled_team);
        obs[2] = std::min(1.0f, static_cast<float>(budget) / 8000.0f);
        obs[3] = std::min(1.0f, static_cast<float>(opp_money) / 8000.0f);
        obs[4] = static_cast<float>(score_t) / static_cast<float>(NUM_MATCH_ROUNDS);
        obs[5] = static_cast<float>(score_ct) / static_cast<float>(NUM_MATCH_ROUNDS);
        obs[6] = static_cast<float>((controlled_team == 0) ? loss_streak_t : loss_streak_ct) / 4.0f;
        obs[7] = (round == 1) ? 1.0f : 0.0f;
        const size_t base_op = (controlled_team == 0) ? 0u : 2u;
        obs[8] = static_cast<float>(loadout_weapons[base_op]) / 4.0f;
        obs[9] = loadout_armors[base_op] / 100.0f;
        obs[10] = static_cast<float>(NUM_MATCH_ROUNDS - round + 1) / static_cast<float>(NUM_MATCH_ROUNDS);
        obs[11] = (score_t - score_ct) / static_cast<float>(NUM_MATCH_ROUNDS);
        for (size_t t = 0; t < 6; ++t) {
            obs[12 + t * 2 + 0] = (budget >= buy_tiers()[t].cost) ? 1.0f : 0.0f;
            obs[12 + t * 2 + 1] = static_cast<float>(buy_tiers()[t].cost) / 6000.0f;
        }
        return obs;
    }

    float apply_buy(int team, int tier_idx) {
        const int clamped = std::clamp(tier_idx, 0, 5);
        int& budget = (team == 0) ? money_t : money_ct;
        const auto& tier = buy_tiers()[static_cast<size_t>(clamped)];
        const int chosen = (budget >= tier.cost) ? clamped : 0;
        const auto& eff = buy_tiers()[static_cast<size_t>(chosen)];
        budget -= eff.cost;
        if (team == controlled_team) {
            last_chosen_tier = chosen;
        }
        const int start = (team == 0) ? 0 : 2;
        for (int i = start; i < start + 2; ++i) {
            const size_t ui = static_cast<size_t>(i);
            if (chosen > 0) {
                loadout_weapons[ui] = (team == 0) ? eff.t_weapon : eff.ct_weapon;
                loadout_armors[ui] = std::max(loadout_armors[ui], eff.armor);
                loadout_utils[ui] = eff.util_flags;
            }
        }
        if (chosen >= 4) return 0.10f;
        if (chosen == 0 && budget < 1800) return 0.05f;
        return 0.0f;
    }

    int choose_heuristic_buy(int team) const {
        const int budget = (team == 0) ? money_t : money_ct;
        if (budget >= 4400) return 4;
        if (budget >= 3100) return 3;
        if (budget >= 2200) return 2;
        if (budget >= 1000 && round > 1) return 1;
        return 0;
    }

    void settle_round(int winner_team, bool bomb_planted, bool bomb_exploded, int team_kills, const std::array<bool, 4>& alive) {
        if (winner_team == 0) {
            score_t += 1;
            loss_streak_t = 0;
            loss_streak_ct = std::min(4, loss_streak_ct + 1);
            money_t = std::min(10000, money_t + (bomb_exploded ? 3500 : 3250));
            money_ct = std::min(10000, money_ct + 1400 + loss_streak_ct * 500);
        } else {
            score_ct += 1;
            loss_streak_ct = 0;
            loss_streak_t = std::min(4, loss_streak_t + 1);
            money_ct = std::min(10000, money_ct + 3250);
            money_t = std::min(10000, money_t + 1400 + loss_streak_t * 500 + (bomb_planted ? 800 : 0));
        }
        if (controlled_team == 0) money_t = std::min(10000, money_t + team_kills * 300);
        else money_ct = std::min(10000, money_ct + team_kills * 300);

        for (size_t i = 0; i < 4; ++i) {
            if (!alive[i]) {
                loadout_weapons[i] = 0;
                loadout_armors[i] = 0.0f;
                loadout_utils[i] = 0u;
            }
        }
        round += 1;
    }

    std::string json_context() const {
        std::ostringstream oss;
        oss << "{\"game\":\"Counter-Strike 2\",\"round\":" << round
            << ",\"side\":\"" << (controlled_team == 0 ? "T" : "CT")
            << "\",\"money\":" << active_money()
            << ",\"score_t\":" << score_t
            << ",\"score_ct\":" << score_ct
            << ",\"chosen_tier\":\"" << buy_tiers()[static_cast<size_t>(last_chosen_tier)].name
            << "\",\"offers\":[";
        for (size_t i = 0; i < 6; ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << buy_tiers()[i].name << "\"";
        }
        oss << "]}";
        return oss.str();
    }
};

} // namespace cs2
