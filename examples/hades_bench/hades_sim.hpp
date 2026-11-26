#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace hades {

constexpr float ARENA_HALF = 12.0f;
constexpr int MAX_CHAMBER_TICKS = 120;
constexpr int NUM_CHAMBERS = 5;
constexpr uint32_t COMBAT_OBS_DIM = 48;
constexpr uint32_t BUILD_OBS_DIM = 42;

enum class CombatAction : int32_t {
    None = 0,
    Attack = 1,
    Special = 2,
    Cast = 3,
    Dash = 4,
    Call = 5,
};

struct WeaponDef {
    int id;
    const char* name;
    float atk_dmg;
    float atk_reach;
    float spec_dmg;
    float spec_radius;
    int atk_lock;
    int spec_cd;
};

inline const std::array<WeaponDef, 3>& weapons() {
    static const std::array<WeaponDef, 3> kWeapons = {{
        {0, "Espada Estigia", 20.0f, 2.7f, 30.0f, 3.6f, 3, 9},
        {1, "Arco Coracao-Buscador", 17.0f, 9.2f, 24.0f, 6.2f, 4, 10},
        {2, "Lanca Eterna", 19.0f, 4.1f, 28.0f, 4.8f, 3, 8},
    }};
    return kWeapons;
}

struct Offer {
    std::string name;
    int category; // 0=weapon, 1=boon, 2=shop_item
    int slot;     // 0=weapon, 1=attack, 2=special, 3=cast, 4=dash, 5=passive/item
    int rarity;   // 0=Comum, 1=Raro, 2=Epico
    float atk_delta;
    float spec_delta;
    float cast_delta;
    float speed_delta;
    float max_hp_delta;
    float heal_amount;
    float crit_delta;
    float lifesteal_delta;
    bool grants_deflect_dash;
    int extra_dash_charge;
    int gold_cost;
    float synergy_score;
};

struct BuildState {
    int weapon_id = 0;
    float max_hp = 100.0f;
    float hp = 100.0f;
    int gold = 60;
    int rerolls = 2;
    float atk_mult = 1.0f;
    float special_mult = 1.0f;
    float cast_mult = 1.0f;
    float speed_mult = 1.0f;
    int dash_charges_max = 1;
    bool deflect_dash = false;
    float crit_chance = 0.05f;
    float lifesteal = 0.0f;
    int filled_slots_mask = 0;
    std::vector<std::string> boon_tags;

    void apply_offer(const Offer& o) {
        if (o.category == 0) {
            weapon_id = std::clamp(o.slot, 0, 2);
            boon_tags.push_back(o.name);
            return;
        }
        if (o.gold_cost > 0) {
            gold = std::max(0, gold - o.gold_cost);
        }
        atk_mult = std::min(3.0f, atk_mult + o.atk_delta);
        special_mult = std::min(3.0f, special_mult + o.spec_delta);
        cast_mult = std::min(3.0f, cast_mult + o.cast_delta);
        speed_mult = std::min(1.8f, speed_mult + o.speed_delta);
        if (o.max_hp_delta > 0.0f) {
            max_hp += o.max_hp_delta;
            hp = std::min(max_hp, hp + o.max_hp_delta);
        }
        if (o.heal_amount > 0.0f) {
            hp = std::min(max_hp, hp + o.heal_amount);
        }
        crit_chance = std::min(0.65f, crit_chance + o.crit_delta);
        lifesteal = std::min(0.25f, lifesteal + o.lifesteal_delta);
        if (o.grants_deflect_dash) {
            deflect_dash = true;
        }
        dash_charges_max = std::min(3, dash_charges_max + o.extra_dash_charge);
        filled_slots_mask |= (1 << std::clamp(o.slot, 0, 7));
        boon_tags.push_back(o.name);
    }
};

struct Enemy {
    float x = 0.0f;
    float y = 0.0f;
    float hp = 60.0f;
    float max_hp = 60.0f;
    int kind = 0; // 0=melee striker, 1=ranged caster, 2=mini-boss
    int telegraph = 0;
    int cooldown = 0;
    bool alive = true;
    bool burst_pending = false;
    bool has_custom_aim = false;
    float aim_x = 0.0f;
    float aim_y = 0.0f;
};

struct EnemyControlOverride {
    int enemy_index = -1;
    float move_x = 0.0f;
    float move_y = 0.0f;
    float aim_x = 0.0f;
    float aim_y = 0.0f;
    bool trigger_primary = false;
    bool trigger_burst = false;
};

struct VisualFx {
    float x = 0.0f;
    float y = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float radius = 1.5f;
    int kind = 0; // 0=slash, 1=special pulse, 2=call nova, 3=dash ghost, 4=enemy burst
    int ttl = 5;
    int max_ttl = 5;
};

struct Projectile {
    float x = 0.0f;
    float y = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float dmg = 10.0f;
    bool from_player = false;
    bool active = false;
};

struct CombatStepResult {
    float reward = 0.0f;
    bool cleared = false;
    bool dead = false;
    float dmg_dealt = 0.0f;
    float dmg_taken = 0.0f;
    int dodged_hits = 0;
};

class CombatChamber {
public:
    float px = 0.0f, py = 0.0f, pvx = 0.0f, pvy = 0.0f;
    float aim_x = 1.0f, aim_y = 0.0f;
    int dash_charges = 1;
    int dash_recharge = 0;
    int iframe_ticks = 0;
    int action_lock = 0;
    int special_cd = 0;
    int cast_ammo = 3;
    int cast_recharge = 0;
    int combo_step = 0;
    float call_gauge = 0.0f;
    int tick = 0;
    int chamber_idx = 1;
    BuildState build{};
    std::vector<Enemy> enemies;
    std::vector<Projectile> projectiles;
    std::vector<VisualFx> vfx;

    void reset(uint64_t seed, int chamber, const BuildState& in_build) {
        rng_.seed(seed);
        chamber_idx = std::clamp(chamber, 1, NUM_CHAMBERS);
        build = in_build;
        px = -6.0f;
        py = 0.0f;
        pvx = 0.0f;
        pvy = 0.0f;
        aim_x = 1.0f;
        aim_y = 0.0f;
        dash_charges = build.dash_charges_max;
        dash_recharge = 0;
        iframe_ticks = 0;
        action_lock = 0;
        special_cd = 0;
        cast_ammo = 3;
        cast_recharge = 0;
        combo_step = 0;
        call_gauge = 0.25f;
        tick = 0;
        enemies.clear();
        projectiles.clear();
        vfx.clear();

        std::uniform_real_distribution<float> ydist(-6.5f, 6.5f);
        if (chamber_idx < NUM_CHAMBERS) {
            const int count = 1 + chamber_idx;
            for (int i = 0; i < count; ++i) {
                Enemy e;
                e.x = 3.5f + static_cast<float>(i % 2) * 3.0f;
                e.y = ydist(rng_);
                e.kind = (i % 2 == 1) ? 1 : 0;
                e.max_hp = 48.0f + static_cast<float>(chamber_idx) * 14.0f;
                e.hp = e.max_hp;
                e.cooldown = 8 + i * 3;
                enemies.push_back(e);
            }
        } else {
            // Chamber 5 Mini-Boss + 2 acolytes
            Enemy boss;
            boss.x = 6.5f;
            boss.y = 0.0f;
            boss.kind = 2;
            boss.max_hp = 230.0f;
            boss.hp = boss.max_hp;
            boss.cooldown = 10;
            enemies.push_back(boss);
            for (int i = 0; i < 2; ++i) {
                Enemy add;
                add.x = 4.0f;
                add.y = (i == 0) ? -4.5f : 4.5f;
                add.kind = 1;
                add.max_hp = 65.0f;
                add.hp = add.max_hp;
                add.cooldown = 12 + i * 4;
                enemies.push_back(add);
            }
        }
    }

    std::array<uint8_t, 6> action_mask() const {
        std::array<uint8_t, 6> m{1, 0, 0, 0, 0, 0};
        m[1] = static_cast<uint8_t>(action_lock == 0 ? 1 : 0);
        m[2] = static_cast<uint8_t>((action_lock == 0 && special_cd == 0) ? 1 : 0);
        m[3] = static_cast<uint8_t>((action_lock == 0 && cast_ammo > 0) ? 1 : 0);
        m[4] = static_cast<uint8_t>(dash_charges > 0 ? 1 : 0);
        m[5] = static_cast<uint8_t>(call_gauge >= 1.0f ? 1 : 0);
        return m;
    }

    float nearest_enemy_dist() const {
        float best = 40.0f;
        for (const auto& e : enemies) {
            if (!e.alive) {
                continue;
            }
            const float dx = e.x - px;
            const float dy = e.y - py;
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
        }
        return best;
    }

    std::array<float, COMBAT_OBS_DIM> build_obs() const {
        std::array<float, COMBAT_OBS_DIM> obs{};
        obs.fill(0.0f);

        obs[0] = px / ARENA_HALF;
        obs[1] = py / ARENA_HALF;
        obs[2] = pvx / 15.0f;
        obs[3] = pvy / 15.0f;
        obs[4] = build.hp / std::max(1.0f, build.max_hp);
        obs[5] = static_cast<float>(dash_charges) / 3.0f;
        obs[6] = static_cast<float>(dash_recharge) / 20.0f;
        obs[7] = static_cast<float>(cast_ammo) / 3.0f;
        obs[8] = std::min(1.0f, call_gauge);
        obs[9] = static_cast<float>(combo_step) / 3.0f;

        obs[10] = (build.weapon_id == 0) ? 1.0f : 0.0f;
        obs[11] = (build.weapon_id == 1) ? 1.0f : 0.0f;
        obs[12] = (build.weapon_id == 2) ? 1.0f : 0.0f;
        obs[13] = build.atk_mult / 3.0f;
        obs[14] = build.special_mult / 3.0f;
        obs[15] = build.cast_mult / 3.0f;
        obs[16] = build.speed_mult / 1.8f;
        obs[17] = build.deflect_dash ? 1.0f : 0.0f;

        std::vector<std::pair<float, size_t>> e_sorted;
        for (size_t i = 0; i < enemies.size(); ++i) {
            if (!enemies[i].alive) {
                continue;
            }
            const float dx = enemies[i].x - px;
            const float dy = enemies[i].y - py;
            e_sorted.emplace_back(std::sqrt(dx * dx + dy * dy), i);
        }
        std::sort(e_sorted.begin(), e_sorted.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        for (size_t k = 0; k < 3 && k < e_sorted.size(); ++k) {
            const auto& e = enemies[e_sorted[k].second];
            const size_t base = 18 + k * 6;
            obs[base + 0] = (e.x - px) / (2.0f * ARENA_HALF);
            obs[base + 1] = (e.y - py) / (2.0f * ARENA_HALF);
            obs[base + 2] = e_sorted[k].first / 34.0f;
            obs[base + 3] = e.hp / std::max(1.0f, e.max_hp);
            obs[base + 4] = static_cast<float>(e.kind) / 2.0f;
            obs[base + 5] = static_cast<float>(e.telegraph) / 8.0f;
        }

        std::vector<std::pair<float, size_t>> p_sorted;
        for (size_t i = 0; i < projectiles.size(); ++i) {
            if (!projectiles[i].active || projectiles[i].from_player) {
                continue;
            }
            const float dx = projectiles[i].x - px;
            const float dy = projectiles[i].y - py;
            p_sorted.emplace_back(std::sqrt(dx * dx + dy * dy), i);
        }
        std::sort(p_sorted.begin(), p_sorted.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        for (size_t k = 0; k < 3 && k < p_sorted.size(); ++k) {
            const auto& pr = projectiles[p_sorted[k].second];
            const size_t base = 36 + k * 4;
            obs[base + 0] = (pr.x - px) / (2.0f * ARENA_HALF);
            obs[base + 1] = (pr.y - py) / (2.0f * ARENA_HALF);
            obs[base + 2] = pr.vx / 15.0f;
            obs[base + 3] = pr.vy / 15.0f;
        }

        return obs;
    }

    bool spawn_extra_enemy(int kind = -1) {
        if (enemies.size() >= 12) {
            return false;
        }
        std::uniform_int_distribution<int> kind_dist(0, 1);
        std::uniform_real_distribution<float> ydist(-8.0f, 8.0f);
        Enemy e;
        e.kind = (kind >= 0 && kind <= 2) ? kind : kind_dist(rng_);
        e.x = (px >= 0.0f) ? -9.5f : 9.5f;
        e.y = ydist(rng_);
        e.max_hp = (e.kind == 2) ? 160.0f : (52.0f + static_cast<float>(chamber_idx) * 12.0f);
        e.hp = e.max_hp;
        e.cooldown = 6;
        enemies.push_back(e);
        VisualFx fx;
        fx.x = e.x;
        fx.y = e.y;
        fx.radius = 2.0f;
        fx.kind = 4;
        fx.ttl = 8;
        fx.max_ttl = 8;
        vfx.push_back(fx);
        return true;
    }

    int fire_hazard_barrage() {
        const float origin_x = (px >= 0.0f) ? -10.5f : 10.5f;
        const float origin_y = (py >= 0.0f) ? -7.5f : 7.5f;
        const float base_ang = std::atan2(py - origin_y, px - origin_x);
        int fired = 0;
        for (int i = -2; i <= 2; ++i) {
            const float ang = base_ang + static_cast<float>(i) * 0.22f;
            Projectile shot;
            shot.x = origin_x;
            shot.y = origin_y;
            shot.vx = std::cos(ang) * 9.5f;
            shot.vy = std::sin(ang) * 9.5f;
            shot.dmg = 12.0f;
            shot.from_player = false;
            shot.active = true;
            projectiles.push_back(shot);
            ++fired;
        }
        VisualFx fx;
        fx.x = origin_x;
        fx.y = origin_y;
        fx.radius = 2.4f;
        fx.kind = 4;
        fx.ttl = 7;
        fx.max_ttl = 7;
        vfx.push_back(fx);
        return fired;
    }

    CombatStepResult step(int32_t discrete_act, const float* cont) {
        return step_with_overrides(discrete_act, cont, nullptr);
    }

    CombatStepResult step_with_overrides(
        int32_t discrete_act,
        const float* cont,
        const EnemyControlOverride* enemy_override
    ) {
        CombatStepResult res;
        const float prev_dist = nearest_enemy_dist();
        const auto mask = action_mask();
        const int32_t act = (discrete_act >= 0 && discrete_act < 6 && mask[static_cast<size_t>(discrete_act)] == 1)
                                ? discrete_act
                                : 0;

        for (auto& fx : vfx) {
            fx.x += fx.vx * 0.05f;
            fx.y += fx.vy * 0.05f;
            fx.ttl -= 1;
        }
        vfx.erase(
            std::remove_if(vfx.begin(), vfx.end(), [](const VisualFx& f) { return f.ttl <= 0; }),
            vfx.end()
        );

        float mx = std::clamp(cont[0], -1.0f, 1.0f);
        float my = std::clamp(cont[1], -1.0f, 1.0f);
        const float mmag = std::sqrt(mx * mx + my * my);
        if (mmag > 1.0f) {
            mx /= mmag;
            my /= mmag;
        }

        float ax = std::clamp(cont[2], -1.0f, 1.0f);
        float ay = std::clamp(cont[3], -1.0f, 1.0f);
        const float amag = std::sqrt(ax * ax + ay * ay);
        if (amag > 0.08f) {
            aim_x = ax / amag;
            aim_y = ay / amag;
        } else if (mmag > 0.08f) {
            aim_x = mx / mmag;
            aim_y = my / mmag;
        }

        const auto& w = weapons()[static_cast<size_t>(build.weapon_id)];
        const float dt = 0.05f;

        if (act == static_cast<int32_t>(CombatAction::Dash)) {
            dash_charges -= 1;
            iframe_ticks = 4;
            const float dx_dir = (mmag > 0.08f) ? (mx / mmag) : aim_x;
            const float dy_dir = (mmag > 0.08f) ? (my / mmag) : aim_y;
            pvx = dx_dir * 26.0f * build.speed_mult;
            pvy = dy_dir * 26.0f * build.speed_mult;
            vfx.push_back(VisualFx{px, py, 0.0f, 0.0f, 1.3f, 3, 5, 5});
        } else {
            const float move_speed = (action_lock > 0 ? 4.0f : 9.0f) * build.speed_mult;
            pvx = mx * move_speed;
            pvy = my * move_speed;
        }

        px = std::clamp(px + pvx * dt, -ARENA_HALF, ARENA_HALF);
        py = std::clamp(py + pvy * dt, -ARENA_HALF, ARENA_HALF);

        auto deal_player_damage = [&](Enemy& e, float base_dmg) {
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            const float crit_mul = (u01(rng_) < build.crit_chance) ? 1.6f : 1.0f;
            const float dmg = base_dmg * crit_mul;
            const float actual = std::min(e.hp, dmg);
            e.hp -= actual;
            res.dmg_dealt += actual;
            call_gauge = std::min(1.0f, call_gauge + actual * 0.004f);
            if (build.lifesteal > 0.0f) {
                build.hp = std::min(build.max_hp, build.hp + actual * build.lifesteal);
            }
            if (e.hp <= 0.0f) {
                e.alive = false;
                res.reward += 1.5f;
            }
        };

        if (act == static_cast<int32_t>(CombatAction::Attack)) {
            action_lock = w.atk_lock;
            const float combo_mul = 1.0f + 0.25f * static_cast<float>(combo_step);
            combo_step = (combo_step + 1) % 3;
            if (build.weapon_id == 1) {
                // Bow fires fast aimed arrow
                Projectile pr;
                pr.x = px;
                pr.y = py;
                pr.vx = aim_x * 22.0f;
                pr.vy = aim_y * 22.0f;
                pr.dmg = w.atk_dmg * build.atk_mult * combo_mul;
                pr.from_player = true;
                pr.active = true;
                projectiles.push_back(pr);
            } else {
                vfx.push_back(VisualFx{px + aim_x * 1.1f, py + aim_y * 1.1f, 0.0f, 0.0f, w.atk_reach, 0, 4, 4});
                for (auto& e : enemies) {
                    if (!e.alive) {
                        continue;
                    }
                    const float dx = e.x - px;
                    const float dy = e.y - py;
                    const float d = std::sqrt(dx * dx + dy * dy);
                    if (d <= w.atk_reach) {
                        const float dot = (dx * aim_x + dy * aim_y) / std::max(0.01f, d);
                        if (d < 1.3f || dot > 0.15f) {
                            deal_player_damage(e, w.atk_dmg * build.atk_mult * combo_mul);
                        }
                    }
                }
            }
        } else if (act == static_cast<int32_t>(CombatAction::Special)) {
            action_lock = w.atk_lock + 1;
            special_cd = w.spec_cd;
            vfx.push_back(VisualFx{px, py, 0.0f, 0.0f, w.spec_radius, 1, 5, 5});
            for (auto& e : enemies) {
                if (!e.alive) {
                    continue;
                }
                const float dx = e.x - px;
                const float dy = e.y - py;
                const float d = std::sqrt(dx * dx + dy * dy);
                if (d <= w.spec_radius) {
                    deal_player_damage(e, w.spec_dmg * build.special_mult);
                }
            }
        } else if (act == static_cast<int32_t>(CombatAction::Cast)) {
            action_lock = 2;
            cast_ammo -= 1;
            Projectile pr;
            pr.x = px;
            pr.y = py;
            pr.vx = aim_x * 18.0f;
            pr.vy = aim_y * 18.0f;
            pr.dmg = 24.0f * build.cast_mult;
            pr.from_player = true;
            pr.active = true;
            projectiles.push_back(pr);
        } else if (act == static_cast<int32_t>(CombatAction::Call)) {
            call_gauge = 0.0f;
            iframe_ticks = std::max(iframe_ticks, 6);
            vfx.push_back(VisualFx{px, py, 0.0f, 0.0f, 8.5f, 2, 8, 8});
            for (auto& e : enemies) {
                if (!e.alive) {
                    continue;
                }
                const float dx = e.x - px;
                const float dy = e.y - py;
                if (std::sqrt(dx * dx + dy * dy) <= 8.5f) {
                    deal_player_damage(e, 55.0f * build.special_mult);
                }
            }
        }

        // Update projectiles
        for (auto& pr : projectiles) {
            if (!pr.active) {
                continue;
            }
            pr.x += pr.vx * dt * 2.0f;
            pr.y += pr.vy * dt * 2.0f;
            if (std::abs(pr.x) > ARENA_HALF + 1.0f || std::abs(pr.y) > ARENA_HALF + 1.0f) {
                pr.active = false;
                continue;
            }
            if (pr.from_player) {
                for (auto& e : enemies) {
                    if (!e.alive) {
                        continue;
                    }
                    const float dx = e.x - pr.x;
                    const float dy = e.y - pr.y;
                    if (dx * dx + dy * dy <= 1.15f * 1.15f) {
                        deal_player_damage(e, pr.dmg);
                        pr.active = false;
                        break;
                    }
                }
            } else {
                const float dx = px - pr.x;
                const float dy = py - pr.y;
                if (dx * dx + dy * dy <= 0.95f * 0.95f) {
                    if (iframe_ticks > 0) {
                        res.dodged_hits += 1;
                        res.reward += 0.35f;
                        if (build.deflect_dash) {
                            pr.from_player = true;
                            pr.vx = -pr.vx * 1.3f;
                            pr.vy = -pr.vy * 1.3f;
                            pr.dmg = 22.0f;
                        } else {
                            pr.active = false;
                        }
                    } else {
                        build.hp = std::max(0.0f, build.hp - pr.dmg);
                        res.dmg_taken += pr.dmg;
                        pr.active = false;
                    }
                }
            }
        }

        // Update enemies (autonomous AI unless overridden by user control)
        for (size_t eidx = 0; eidx < enemies.size(); ++eidx) {
            auto& e = enemies[eidx];
            if (!e.alive) {
                continue;
            }
            const float dx = px - e.x;
            const float dy = py - e.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const float inv = 1.0f / std::max(0.01f, dist);
            const bool is_human = (enemy_override != nullptr &&
                                   static_cast<size_t>(std::max(-1, enemy_override->enemy_index)) == eidx &&
                                   enemy_override->enemy_index >= 0);

            if (is_human) {
                float emx = std::clamp(enemy_override->move_x, -1.0f, 1.0f);
                float emy = std::clamp(enemy_override->move_y, -1.0f, 1.0f);
                const float emmag = std::sqrt(emx * emx + emy * emy);
                if (emmag > 1.0f) {
                    emx /= emmag;
                    emy /= emmag;
                }
                const float human_spd = (e.kind == 2) ? 6.2f : 7.0f;
                e.x = std::clamp(e.x + emx * human_spd * dt, -ARENA_HALF, ARENA_HALF);
                e.y = std::clamp(e.y + emy * human_spd * dt, -ARENA_HALF, ARENA_HALF);

                const float eamag = std::sqrt(
                    enemy_override->aim_x * enemy_override->aim_x +
                    enemy_override->aim_y * enemy_override->aim_y);
                if (eamag > 0.05f) {
                    e.has_custom_aim = true;
                    e.aim_x = enemy_override->aim_x / eamag;
                    e.aim_y = enemy_override->aim_y / eamag;
                }
            }

            if (e.telegraph > 0) {
                e.telegraph -= 1;
                if (e.telegraph == 0) {
                    const float dir_x = e.has_custom_aim ? e.aim_x : (dx * inv);
                    const float dir_y = e.has_custom_aim ? e.aim_y : (dy * inv);
                    const bool fire_burst = e.burst_pending;
                    e.burst_pending = false;
                    e.has_custom_aim = false;

                    if (fire_burst) {
                        const float base_ang = std::atan2(dir_y, dir_x);
                        for (int k = -2; k <= 2; ++k) {
                            const float ang = base_ang + static_cast<float>(k) * 0.22f;
                            Projectile shot;
                            shot.x = e.x;
                            shot.y = e.y;
                            shot.vx = std::cos(ang) * 10.0f;
                            shot.vy = std::sin(ang) * 10.0f;
                            shot.dmg = 12.0f;
                            shot.from_player = false;
                            shot.active = true;
                            projectiles.push_back(shot);
                        }
                        vfx.push_back(VisualFx{e.x, e.y, 0.0f, 0.0f, 2.5f, 4, 6, 6});
                    } else if (e.kind == 0 && !is_human && dist <= 2.5f) {
                        if (iframe_ticks > 0) {
                            res.dodged_hits += 1;
                            res.reward += 0.35f;
                        } else {
                            const float hit = 14.0f;
                            build.hp = std::max(0.0f, build.hp - hit);
                            res.dmg_taken += hit;
                        }
                    } else if (e.kind == 0 && is_human) {
                        // Human striker performs melee slam + short shockwave dart in aim direction
                        if (dist <= 2.8f) {
                            if (iframe_ticks > 0) {
                                res.dodged_hits += 1;
                                res.reward += 0.35f;
                            } else {
                                const float hit = 15.0f;
                                build.hp = std::max(0.0f, build.hp - hit);
                                res.dmg_taken += hit;
                            }
                        }
                        vfx.push_back(VisualFx{e.x, e.y, 0.0f, 0.0f, 2.8f, 4, 5, 5});
                    } else if (e.kind == 1) {
                        Projectile shot;
                        shot.x = e.x;
                        shot.y = e.y;
                        shot.vx = dir_x * 10.5f;
                        shot.vy = dir_y * 10.5f;
                        shot.dmg = 12.0f;
                        shot.from_player = false;
                        shot.active = true;
                        projectiles.push_back(shot);
                    } else if (e.kind == 2) {
                        if (dist <= 3.2f) {
                            if (iframe_ticks > 0) {
                                res.dodged_hits += 1;
                                res.reward += 0.45f;
                            } else {
                                const float hit = 20.0f;
                                build.hp = std::max(0.0f, build.hp - hit);
                                res.dmg_taken += hit;
                            }
                        }
                        for (int k = 0; k < 4; ++k) {
                            const float ang = static_cast<float>(k) * 1.570796f + static_cast<float>(tick) * 0.1f;
                            Projectile shot;
                            shot.x = e.x;
                            shot.y = e.y;
                            shot.vx = std::cos(ang) * 9.5f;
                            shot.vy = std::sin(ang) * 9.5f;
                            shot.dmg = 13.0f;
                            shot.from_player = false;
                            shot.active = true;
                            projectiles.push_back(shot);
                        }
                    }
                    e.cooldown = (e.kind == 2) ? 14 : (is_human ? 10 : 18);
                }
            } else if (is_human) {
                if (e.cooldown > 0) {
                    e.cooldown -= 1;
                } else if (enemy_override->trigger_burst) {
                    e.burst_pending = true;
                    e.telegraph = 5;
                } else if (enemy_override->trigger_primary) {
                    e.burst_pending = false;
                    e.telegraph = 4;
                }
            } else {
                const float desired = (e.kind == 1) ? 6.5f : 1.7f;
                const float spd = (e.kind == 2) ? 3.8f : 4.6f;
                if (dist > desired) {
                    e.x += dx * inv * spd * dt;
                    e.y += dy * inv * spd * dt;
                } else if (e.kind == 1 && dist < 4.0f) {
                    e.x -= dx * inv * spd * dt;
                    e.y -= dy * inv * spd * dt;
                }
                e.x = std::clamp(e.x, -ARENA_HALF, ARENA_HALF);
                e.y = std::clamp(e.y, -ARENA_HALF, ARENA_HALF);

                if (e.cooldown > 0) {
                    e.cooldown -= 1;
                } else {
                    const float trigger_range = (e.kind == 1) ? 14.0f : 3.2f;
                    if (dist <= trigger_range || e.kind == 2) {
                        e.telegraph = (e.kind == 2) ? 7 : 6;
                    }
                }
            }
        }

        // Tick timers & cooldowns
        if (iframe_ticks > 0) {
            iframe_ticks -= 1;
        }
        if (action_lock > 0) {
            action_lock -= 1;
        }
        if (special_cd > 0) {
            special_cd -= 1;
        }
        if (dash_charges < build.dash_charges_max) {
            dash_recharge += 1;
            if (dash_recharge >= 16) {
                dash_charges += 1;
                dash_recharge = 0;
            }
        }
        if (cast_ammo < 3) {
            cast_recharge += 1;
            if (cast_recharge >= 22) {
                cast_ammo += 1;
                cast_recharge = 0;
            }
        }

        tick += 1;
        const bool any_alive = std::any_of(enemies.begin(), enemies.end(), [](const Enemy& e) {
            return e.alive;
        });

        res.cleared = !any_alive;
        res.dead = (build.hp <= 0.0f);

        const float new_dist = nearest_enemy_dist();
        if (prev_dist > w.atk_reach) {
            res.reward += 0.12f * (prev_dist - new_dist);
        }
        res.reward += 0.045f * res.dmg_dealt - 0.06f * res.dmg_taken - 0.005f;
        if (res.cleared) {
            res.reward += 2.5f;
        } else if (res.dead) {
            res.reward -= 2.0f;
        }
        return res;
    }

private:
    std::mt19937_64 rng_{0};
};

class BuildDraftState {
public:
    int chamber = 0; // 0 = weapon screen, 1..5 = boon/shop between chambers
    bool is_shop = false;
    BuildState build{};
    std::array<Offer, 3> current_offers{};
    std::mt19937_64 rng_{0};

    void reset(uint64_t seed) {
        rng_.seed(seed);
        chamber = 0;
        is_shop = false;
        build = BuildState{};
        generate_weapon_offers();
    }

    void generate_weapon_offers() {
        is_shop = false;
        current_offers = {{
            {"Espada Estigia (Equilibrada)", 0, 0, 1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.85f},
            {"Arco Coracao-Buscador (Longo Alcance)", 0, 1, 1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.80f},
            {"Lanca Eterna (Alcance Medio)", 0, 2, 1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.82f},
        }};
    }

    void generate_boon_or_shop(int next_chamber) {
        chamber = next_chamber;
        is_shop = (next_chamber == 3);

        static const std::vector<Offer> kBoonPool = {
            {"Atena: Dash Divino (Deflect)", 1, 4, 2, 0.08f, 0.0f, 0.0f, 0.12f, 0.0f, 0.0f, 0.0f, 0.0f, true, 0, 0, 1.00f},
            {"Artemis: Golpe Mortal (+Critico +Atk)", 1, 1, 2, 0.45f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.22f, 0.0f, false, 0, 0, 0.95f},
            {"Hermes: Reflexo Veloz (+1 Dash +Vel)", 1, 4, 2, 0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, false, 1, 0, 0.92f},
            {"Zeus: Especial Relampago (+Especial)", 1, 2, 1, 0.0f, 0.55f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.78f},
            {"Afrodite: Golpe Apaixonado (+Atk)", 1, 1, 1, 0.40f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.74f},
            {"Dionisio: Cast Festivo (+Cast)", 1, 3, 1, 0.0f, 0.0f, 0.50f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.60f},
            {"Demeter: Vitalidade (+30 MaxHP)", 1, 5, 0, 0.0f, 0.0f, 0.0f, 0.0f, 30.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.55f},
            {"Ares: Sifao Sanguineo (+Lifesteal)", 1, 5, 2, 0.18f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.08f, false, 0, 0, 0.88f},
            {"Poseidon: Onda Menor (+Vel leve)", 1, 5, 0, 0.10f, 0.10f, 0.0f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 0, 0.35f},
        };

        static const std::vector<Offer> kShopPool = {
            {"Loja: Coracao de Centauro (+35 MaxHP)", 2, 5, 1, 0.0f, 0.0f, 0.0f, 0.0f, 35.0f, 0.0f, 0.0f, 0.0f, false, 0, 50, 0.82f},
            {"Loja: Roma do Poder (+35% Atk/+25% Spec)", 2, 1, 2, 0.35f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, 0, 55, 0.90f},
            {"Loja: Giroscopio Caronte (+40 HP Cura)", 2, 5, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 40.0f, 0.0f, 0.0f, false, 0, 35, 0.72f},
            {"Loja: Amuleto Raro (+Critico)", 2, 5, 2, 0.15f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.15f, 0.0f, false, 0, 120, 0.75f},
        };

        const auto& pool = is_shop ? kShopPool : kBoonPool;
        std::vector<size_t> indices(pool.size());
        for (size_t i = 0; i < pool.size(); ++i) {
            indices[i] = i;
        }
        std::shuffle(indices.begin(), indices.end(), rng_);
        for (size_t i = 0; i < 3; ++i) {
            current_offers[i] = pool[indices[i]];
        }
    }

    std::array<uint8_t, 4> action_mask() const {
        std::array<uint8_t, 4> m{0, 0, 0, 0};
        for (size_t i = 0; i < 3; ++i) {
            m[i] = static_cast<uint8_t>(current_offers[i].gold_cost <= build.gold ? 1 : 0);
        }
        if (chamber == 0) {
            m[3] = 0; // must pick a weapon
        } else if (is_shop) {
            m[3] = 1; // skip/save gold allowed in shop
        } else {
            m[3] = static_cast<uint8_t>(build.rerolls > 0 ? 1 : 0);
        }
        if (m[0] == 0 && m[1] == 0 && m[2] == 0) {
            m[3] = 1;
        }
        return m;
    }

    std::array<float, BUILD_OBS_DIM> build_obs() const {
        std::array<float, BUILD_OBS_DIM> obs{};
        obs.fill(0.0f);
        obs[0] = static_cast<float>(chamber) / static_cast<float>(NUM_CHAMBERS);
        obs[1] = is_shop ? 1.0f : 0.0f;
        obs[2] = build.hp / std::max(1.0f, build.max_hp);
        obs[3] = std::min(1.0f, static_cast<float>(build.gold) / 150.0f);
        obs[4] = static_cast<float>(build.rerolls) / 3.0f;
        obs[5] = static_cast<float>(build.weapon_id) / 2.0f;
        obs[6] = build.atk_mult / 3.0f;
        obs[7] = build.special_mult / 3.0f;
        obs[8] = build.cast_mult / 3.0f;
        obs[9] = build.speed_mult / 1.8f;
        obs[10] = build.deflect_dash ? 1.0f : 0.0f;
        obs[11] = build.crit_chance / 0.65f;

        for (size_t i = 0; i < 3; ++i) {
            const auto& o = current_offers[i];
            const size_t base = 12 + i * 10;
            obs[base + 0] = static_cast<float>(o.category) / 2.0f;
            obs[base + 1] = static_cast<float>(o.slot) / 5.0f;
            obs[base + 2] = static_cast<float>(o.rarity) / 2.0f;
            obs[base + 3] = o.atk_delta;
            obs[base + 4] = o.spec_delta;
            obs[base + 5] = o.cast_delta;
            obs[base + 6] = o.speed_delta + static_cast<float>(o.extra_dash_charge) * 0.5f;
            obs[base + 7] = (o.max_hp_delta + o.heal_amount) / 40.0f;
            obs[base + 8] = o.grants_deflect_dash ? 1.0f : o.crit_delta * 3.0f;
            obs[base + 9] = o.synergy_score - static_cast<float>(o.gold_cost) / 200.0f;
        }
        return obs;
    }

    std::string json_context() const {
        auto escape = [](const std::string& s) {
            std::string out;
            for (char c : s) {
                if (c == '"') {
                    out += "\\\"";
                } else if (c == '\\') {
                    out += "\\\\";
                } else {
                    out += c;
                }
            }
            return out;
        };
        std::ostringstream oss;
        oss << "{\"game\":\"Hades Bench — Build\",\"chamber\":" << chamber
            << ",\"screen\":\"" << (chamber == 0 ? "Escolha de Arma" : (is_shop ? "Loja de Caronte" : "Bencao dos Deuses"))
            << "\",\"hp\":" << static_cast<int>(build.hp)
            << ",\"max_hp\":" << static_cast<int>(build.max_hp)
            << ",\"gold\":" << build.gold
            << ",\"weapon\":\"" << weapons()[static_cast<size_t>(build.weapon_id)].name << "\""
            << ",\"offers\":[";
        for (size_t i = 0; i < 3; ++i) {
            if (i > 0) {
                oss << ",";
            }
            oss << "\"" << escape(current_offers[i].name);
            if (current_offers[i].gold_cost > 0) {
                oss << " (" << current_offers[i].gold_cost << "g)";
            }
            oss << "\"";
        }
        oss << "]}";
        return oss.str();
    }
};

} // namespace hades
