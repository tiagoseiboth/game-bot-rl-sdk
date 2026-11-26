#include "gamebot.h"
#include "gamebot_bridge.hpp"
#include "hades_sim.hpp"
#include "hades_gui.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string combat_spec_json() {
    return R"({
        "obs_dim": 48,
        "action_spec": {
            "kind": "Hybrid",
            "discrete_branches": [6],
            "continuous_dim": 4,
            "low": [-1.0, -1.0, -1.0, -1.0],
            "high": [1.0, 1.0, 1.0, 1.0]
        },
        "action_labels": ["none", "attack", "special", "cast", "dash", "call"],
        "default_safe_action": { "discrete": [0], "continuous": [0.0, 0.0, 0.0, 0.0] }
    })";
}

std::string build_spec_json() {
    return R"({
        "obs_dim": 42,
        "action_spec": { "kind": "Discrete", "n": 4 },
        "action_labels": ["option_0", "option_1", "option_2", "reroll_or_skip"],
        "default_safe_action": { "discrete": [0], "continuous": [] }
    })";
}

struct CombatBridgeEnv final : public gamebot::BridgeGameEnv {
    hades::CombatChamber chamber;
    std::mt19937_64 rng{0};
    hades::EnemyControlOverride active_enemy_override{};
    std::array<float, 4> last_continuous{{0.0f, 0.0f, 1.0f, 0.0f}};
    int32_t last_discrete = 0;
    float last_reward = 0.0f;

    std::string spec_json() const override { return combat_spec_json(); }
    uint32_t obs_dim() const override { return hades::COMBAT_OBS_DIM; }
    uint32_t mask_size() const override { return 6; }
    uint32_t discrete_branches() const override { return 1; }
    uint32_t continuous_dim() const override { return 4; }

    gamebot::StepSnapshot reset(uint64_t seed) override {
        rng.seed(seed);
        hades::BuildState b;
        std::uniform_int_distribution<int> w_dist(0, 2);
        std::uniform_int_distribution<int> c_dist(1, hades::NUM_CHAMBERS);
        std::uniform_real_distribution<float> mul_dist(1.0f, 1.9f);
        b.weapon_id = w_dist(rng);
        b.atk_mult = mul_dist(rng);
        b.special_mult = mul_dist(rng);
        b.cast_mult = mul_dist(rng);
        b.speed_mult = std::uniform_real_distribution<float>(1.0f, 1.35f)(rng);
        b.dash_charges_max = std::uniform_int_distribution<int>(1, 2)(rng);
        b.deflect_dash = std::uniform_int_distribution<int>(0, 1)(rng) == 1;
        b.max_hp = 120.0f;
        b.hp = 120.0f;

        chamber.reset(seed + 17, c_dist(rng), b);
        last_reward = 0.0f;
        return make_snapshot(0.0f, false, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& continuous
    ) override {
        last_discrete = discrete[0];
        for (size_t i = 0; i < 4 && i < continuous.size(); ++i) {
            last_continuous[i] = continuous[i];
        }
        const hades::EnemyControlOverride* ovr =
            (active_enemy_override.enemy_index >= 0) ? &active_enemy_override : nullptr;
        const auto res = chamber.step_with_overrides(discrete[0], continuous.data(), ovr);
        last_reward = res.reward;
        const bool truncated = !res.cleared && !res.dead && chamber.tick >= hades::MAX_CHAMBER_TICKS;
        return make_snapshot(res.reward, res.cleared || res.dead, truncated);
    }

private:
    gamebot::StepSnapshot make_snapshot(float reward, bool terminated, bool truncated) const {
        gamebot::StepSnapshot s;
        s.agent_ids = {0};
        const auto obs = chamber.build_obs();
        s.obs.assign(obs.begin(), obs.end());
        const auto mask = chamber.action_mask();
        s.masks.assign(mask.begin(), mask.end());
        s.rewards = {reward};
        s.terminated = {static_cast<uint8_t>(terminated ? 1 : 0)};
        s.truncated = {static_cast<uint8_t>(truncated ? 1 : 0)};
        return s;
    }
};

struct CombatRunStats {
    bool cleared = false;
    float dmg_dealt = 0.0f;
    float dmg_taken = 0.0f;
    int dodged_hits = 0;
    int ticks = 0;
    double total_infer_us = 0.0;
    int infer_calls = 0;
};

std::string combat_json_context(const hades::CombatChamber& ch, const char* act_label) {
    std::ostringstream oss;
    int alive = 0;
    for (const auto& e : ch.enemies) {
        if (e.alive) {
            ++alive;
        }
    }
    oss << "{\"game\":\"Hades Bench — Combate\",\"chamber\":" << ch.chamber_idx
        << ",\"hp\":" << static_cast<int>(ch.build.hp)
        << ",\"max_hp\":" << static_cast<int>(ch.build.max_hp)
        << ",\"weapon\":\"" << hades::weapons()[static_cast<size_t>(ch.build.weapon_id)].name << "\""
        << ",\"alive_enemies\":" << alive
        << ",\"chosen_label\":\"" << act_label << "\"}";
    return oss.str();
}

CombatRunStats play_chamber(
    hades::CombatChamber& chamber,
    BotRuntimeHandle* combat_handle,
    uint64_t seed,
    int chamber_idx,
    hades::BuildState& build,
    std::mt19937_64& rng,
    bool random_combat,
    std::vector<std::string>* out_contexts
) {
    CombatRunStats stats;
    chamber.reset(seed, chamber_idx, build);

    const uint64_t agent_id = 0;
    int32_t out_disc[1] = {0};
    float out_cont[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    BotDecisionSummaryC summary{};

    static const char* kCombatLabels[6] = {"none", "attack", "special", "cast", "dash", "call"};

    for (int t = 0; t < hades::MAX_CHAMBER_TICKS; ++t) {
        const auto obs = chamber.build_obs();
        const auto mask = chamber.action_mask();

        int32_t act = 0;
        float cont[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (!random_combat && combat_handle != nullptr) {
            BotStatus st = bot_runtime_step_batch(
                combat_handle,
                static_cast<uint64_t>(t),
                &agent_id,
                obs.data(),
                obs.size(),
                mask.data(),
                mask.size(),
                1,
                out_disc,
                1,
                out_cont,
                4,
                &summary,
                1
            );
            if (st != BOT_STATUS_OK) {
                char err[256] = {0};
                bot_runtime_last_error(err, sizeof(err));
                std::fprintf(stderr, "combat step_batch error (%d): %s\n", static_cast<int>(st), err);
                std::exit(1);
            }
            act = out_disc[0];
            if (act < 0 || act >= 6 || mask[static_cast<size_t>(act)] != 1) {
                std::fprintf(stderr, "combat bot violated action mask: act=%d\n", act);
                std::exit(1);
            }
            for (int i = 0; i < 4; ++i) {
                cont[i] = out_cont[i];
            }
            stats.total_infer_us += static_cast<double>(summary.latency_us);
            stats.infer_calls += 1;

            if (out_contexts != nullptr) {
                out_contexts->push_back(combat_json_context(chamber, kCombatLabels[act]));
            }
        } else {
            std::vector<int32_t> legal;
            for (int32_t i = 0; i < 6; ++i) {
                if (mask[static_cast<size_t>(i)] == 1) {
                    legal.push_back(i);
                }
            }
            std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            act = legal[pick(rng)];
            for (int i = 0; i < 4; ++i) {
                cont[i] = u(rng);
            }
        }

        const auto step_res = chamber.step(act, cont);
        stats.dmg_dealt += step_res.dmg_dealt;
        stats.dmg_taken += step_res.dmg_taken;
        stats.dodged_hits += step_res.dodged_hits;
        stats.ticks += 1;

        if (step_res.cleared || step_res.dead) {
            stats.cleared = step_res.cleared;
            break;
        }
    }

    build.hp = chamber.build.hp;
    return stats;
}

struct BuildBridgeEnv final : public gamebot::BridgeGameEnv {
    BotRuntimeHandle* combat_handle = nullptr;
    hades::BuildDraftState draft;
    hades::CombatChamber chamber;
    std::mt19937_64 rng{0};
    uint64_t episode_seed = 0;
    int rerolls_this_screen = 0;

    explicit BuildBridgeEnv(BotRuntimeHandle* handle) : combat_handle(handle) {}

    std::string spec_json() const override { return build_spec_json(); }
    uint32_t obs_dim() const override { return hades::BUILD_OBS_DIM; }
    uint32_t mask_size() const override { return 4; }
    uint32_t discrete_branches() const override { return 1; }
    uint32_t continuous_dim() const override { return 0; }

    gamebot::StepSnapshot reset(uint64_t seed) override {
        episode_seed = seed;
        rng.seed(seed);
        rerolls_this_screen = 0;
        draft.reset(seed);
        return make_snapshot(0.0f, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& /*continuous*/
    ) override {
        const auto mask = draft.action_mask();
        int32_t act = discrete[0];
        if (act < 0 || act >= 4 || mask[static_cast<size_t>(act)] == 0) {
            act = 0;
        }

        // Reroll on non-shop boon screen
        if (act == 3 && !draft.is_shop && draft.chamber > 0 && draft.build.rerolls > 0 && rerolls_this_screen < 2) {
            draft.build.rerolls -= 1;
            rerolls_this_screen += 1;
            draft.generate_boon_or_shop(draft.chamber);
            return make_snapshot(-0.02f, false);
        }

        float step_reward = 0.0f;
        if (act < 3) {
            const auto& chosen = draft.current_offers[static_cast<size_t>(act)];
            step_reward += chosen.synergy_score * 0.25f;
            draft.build.apply_offer(chosen);
        }

        const int next_chamber = (draft.chamber == 0) ? 1 : (draft.chamber + 1);
        const auto c_res = play_chamber(
            chamber,
            combat_handle,
            episode_seed * 31u + static_cast<uint64_t>(next_chamber),
            next_chamber,
            draft.build,
            rng,
            false,
            nullptr
        );

        step_reward += c_res.cleared ? 1.5f : -1.5f;
        step_reward += 0.015f * c_res.dmg_dealt - 0.025f * c_res.dmg_taken;
        if (c_res.cleared) {
            draft.build.gold += 35;
        }

        const bool finished = !c_res.cleared || next_chamber >= hades::NUM_CHAMBERS;
        if (!finished) {
            rerolls_this_screen = 0;
            draft.generate_boon_or_shop(next_chamber + 1);
        } else if (c_res.cleared && next_chamber >= hades::NUM_CHAMBERS) {
            step_reward += 2.0f + (draft.build.hp / std::max(1.0f, draft.build.max_hp));
        }
        return make_snapshot(step_reward, finished);
    }

private:
    gamebot::StepSnapshot make_snapshot(float reward, bool terminated) const {
        gamebot::StepSnapshot s;
        s.agent_ids = {0};
        const auto obs = draft.build_obs();
        s.obs.assign(obs.begin(), obs.end());
        const auto mask = draft.action_mask();
        s.masks.assign(mask.begin(), mask.end());
        s.rewards = {reward};
        s.terminated = {static_cast<uint8_t>(terminated ? 1 : 0)};
        s.truncated = {0};
        return s;
    }
};

BotRuntimeHandle* create_ffi_runtime(
    const std::string& manifest_path,
    const std::string& dylib_path,
    bool inspect_full,
    const std::string& jsonl_path,
    bool stochastic = false,
    float temperature = 1.0f,
    BotDecisionCallbackC callback = nullptr,
    void* user_data = nullptr
) {
    BotRuntimeConfigC cfg = bot_runtime_default_config();
    cfg.enable_directml = false;
    cfg.stochastic = stochastic;
    cfg.temperature = temperature;
    cfg.inspect_level = inspect_full ? BOT_INSPECT_LEVEL_C_FULL_DISTRIBUTION : BOT_INSPECT_LEVEL_C_OFF;
    cfg.top_k = 4;
    cfg.ort_dylib_path = dylib_path.empty() ? nullptr : dylib_path.c_str();
    cfg.jsonl_log_path = jsonl_path.empty() ? nullptr : jsonl_path.c_str();

    BotRuntimeHandle* handle = nullptr;
    BotStatus st = bot_runtime_create(manifest_path.c_str(), &cfg, callback, user_data, &handle);
    if (st != BOT_STATUS_OK || handle == nullptr) {
        char err[256] = {0};
        bot_runtime_last_error(err, sizeof(err));
        std::fprintf(stderr, "bot_runtime_create failed (%d): %s\n", static_cast<int>(st), err);
        std::exit(1);
    }
    return handle;
}

void enrich_jsonl_with_contexts(const std::string& path, const std::vector<std::string>& contexts) {
    if (path.empty() || contexts.empty()) {
        return;
    }
    std::ifstream in(path);
    if (!in) {
        return;
    }
    std::vector<std::string> out_lines;
    std::string line;
    size_t idx = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (idx < contexts.size() && line.back() == '}') {
            line.pop_back();
            line += ",\"context\":" + contexts[idx] + "}";
        }
        out_lines.push_back(std::move(line));
        ++idx;
    }
    in.close();

    std::ofstream out(path, std::ios::trunc);
    for (const auto& l : out_lines) {
        out << l << "\n";
    }
}

struct EvalAggregate {
    int full_clears = 0;
    int total_chambers = 0;
    double sum_final_hp = 0.0;
    double sum_dmg_dealt = 0.0;
    double sum_dodges = 0.0;
    double sum_infer_us = 0.0;
    int infer_calls = 0;
};

EvalAggregate evaluate_config(
    int episodes,
    uint64_t base_seed,
    BotRuntimeHandle* combat_handle,
    BotRuntimeHandle* build_handle,
    bool random_combat,
    bool random_build,
    std::vector<std::string>* build_contexts,
    std::vector<std::string>* combat_contexts,
    int record_combat_episodes
) {
    EvalAggregate agg;
    hades::BuildDraftState draft;
    hades::CombatChamber chamber;

    for (int ep = 0; ep < episodes; ++ep) {
        const uint64_t ep_seed = base_seed + static_cast<uint64_t>(ep) * 101u;
        std::mt19937_64 rng(ep_seed);
        draft.reset(ep_seed);

        int chambers_cleared = 0;
        for (int screen = 0; screen < hades::NUM_CHAMBERS; ++screen) {
            int rerolls_here = 0;
            int32_t chosen_opt = 0;
            for (;;) {
                const auto b_obs = draft.build_obs();
                const auto b_mask = draft.action_mask();
                if (!random_build && build_handle != nullptr) {
                    const uint64_t agent_id = 0;
                    BotDecisionSummaryC b_summary{};
                    BotStatus st = bot_runtime_step_batch(
                        build_handle,
                        static_cast<uint64_t>(ep * 10 + screen * 2 + rerolls_here),
                        &agent_id,
                        b_obs.data(),
                        b_obs.size(),
                        b_mask.data(),
                        b_mask.size(),
                        1,
                        &chosen_opt,
                        1,
                        nullptr,
                        0,
                        &b_summary,
                        1
                    );
                    if (st != BOT_STATUS_OK) {
                        std::fprintf(stderr, "build step_batch error: %d\n", static_cast<int>(st));
                        std::exit(1);
                    }
                    if (chosen_opt < 0 || chosen_opt >= 4 || b_mask[static_cast<size_t>(chosen_opt)] != 1) {
                        std::fprintf(stderr, "build bot violated action mask: %d\n", chosen_opt);
                        std::exit(1);
                    }
                    if (build_contexts != nullptr) {
                        build_contexts->push_back(draft.json_context());
                    }
                } else {
                    std::vector<int32_t> legal;
                    for (int32_t i = 0; i < 4; ++i) {
                        if (b_mask[static_cast<size_t>(i)] == 1) {
                            legal.push_back(i);
                        }
                    }
                    std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
                    chosen_opt = legal[pick(rng)];
                }

                if (chosen_opt == 3 && !draft.is_shop && draft.chamber > 0 && draft.build.rerolls > 0 && rerolls_here < 2) {
                    draft.build.rerolls -= 1;
                    rerolls_here += 1;
                    draft.generate_boon_or_shop(draft.chamber);
                    continue;
                }
                break;
            }

            if (chosen_opt < 3) {
                draft.build.apply_offer(draft.current_offers[static_cast<size_t>(chosen_opt)]);
            }

            const int next_ch = screen + 1;
            const bool rec_combat = (combat_contexts != nullptr && ep < record_combat_episodes);
            const auto c_res = play_chamber(
                chamber,
                combat_handle,
                ep_seed * 31u + static_cast<uint64_t>(next_ch),
                next_ch,
                draft.build,
                rng,
                random_combat,
                rec_combat ? combat_contexts : nullptr
            );

            agg.sum_dmg_dealt += static_cast<double>(c_res.dmg_dealt);
            agg.sum_dodges += static_cast<double>(c_res.dodged_hits);
            agg.sum_infer_us += c_res.total_infer_us;
            agg.infer_calls += c_res.infer_calls;

            if (c_res.cleared) {
                chambers_cleared += 1;
                draft.build.gold += 35;
                if (next_ch < hades::NUM_CHAMBERS) {
                    draft.generate_boon_or_shop(next_ch + 1);
                }
            } else {
                break;
            }
        }

        if (chambers_cleared == hades::NUM_CHAMBERS) {
            agg.full_clears += 1;
        }
        agg.total_chambers += chambers_cleared;
        agg.sum_final_hp += static_cast<double>(draft.build.hp);
    }

    return agg;
}

int run_self_tests() {
    hades::CombatChamber ch;
    hades::BuildState b;
    b.dash_charges_max = 1;
    ch.reset(42, 1, b);
    const auto obs = ch.build_obs();
    if (obs.size() != hades::COMBAT_OBS_DIM) {
        return 1;
    }
    const auto m0 = ch.action_mask();
    if (m0[4] != 1) {
        return 2;
    }
    const float cont[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    ch.step(4, cont); // dash
    const auto m1 = ch.action_mask();
    if (m1[4] != 0) {
        return 3; // dash must be masked during recharge
    }

    // Verify i-frame dash avoids incoming enemy projectile
    ch.projectiles.push_back(hades::Projectile{ch.px, ch.py, 0.0f, 0.0f, 15.0f, false, true});
    const float hp_before = ch.build.hp;
    const auto dodge_res = ch.step(0, cont); // still has iframe_ticks from dash
    if (ch.build.hp != hp_before || dodge_res.dodged_hits < 1) {
        return 4;
    }

    hades::BuildDraftState draft;
    draft.reset(7);
    if (draft.build_obs().size() != hades::BUILD_OBS_DIM) {
        return 5;
    }
    if (draft.action_mask()[3] != 0) {
        return 6; // reroll/skip must be masked on weapon screen
    }
    draft.build.gold = 10;
    draft.build.rerolls = 0;
    draft.generate_boon_or_shop(3); // shop screen: all items >= 35g must be masked
    const auto shop_mask = draft.action_mask();
    if (shop_mask[0] != 0 || shop_mask[1] != 0 || shop_mask[2] != 0 || shop_mask[3] != 1) {
        return 7;
    }

    // Invariant 8: human enemy override moves target enemy and fires telegraph cleanly
    ch.reset(99, 2, b);
    const float e0_x_before = ch.enemies[0].x;
    ch.enemies[0].cooldown = 0;
    ch.enemies[0].telegraph = 0;
    hades::EnemyControlOverride ovr;
    ovr.enemy_index = 0;
    ovr.move_x = 1.0f;
    ovr.move_y = 0.0f;
    ovr.aim_x = -1.0f;
    ovr.aim_y = 0.0f;
    ovr.trigger_primary = true;
    const float idle_cont[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    ch.step_with_overrides(0, idle_cont, &ovr);
    if (ch.enemies[0].x <= e0_x_before || ch.enemies[0].telegraph == 0) {
        return 8;
    }
    if (!ch.spawn_extra_enemy(1) || ch.fire_hazard_barrage() != 5) {
        return 9;
    }

    // Invariant 10: NonBlockingBridgeServer must return Idle immediately without blocking
    {
        CombatBridgeEnv nb_env;
        gamebot::NonBlockingBridgeServer nb_server;
        if (!nb_server.start(0, "127.0.0.1", false) || nb_server.port() == 0) {
            return 10;
        }
        const auto pstat = nb_server.poll_once(nb_env);
        if (pstat != gamebot::PollStatus::Idle || nb_server.is_connected()) {
            return 11;
        }
        nb_server.stop();
    }

    std::printf("hades_bench C++ unit tests passed (10/10 invariants)\n");
    return 0;
}

void CALLBACK telemetry_cb(const BotDecisionSummaryC* summary, void* user_data) {
    if (summary == nullptr || user_data == nullptr) {
        return;
    }
    auto* tel = static_cast<hades_gui::LiveTelemetry*>(user_data);
    tel->last_action = summary->chosen_action;
    tel->chosen_prob = summary->chosen_prob;
    tel->entropy = summary->entropy;
    tel->latency_us = summary->latency_us;
    tel->reason_code = static_cast<int>(summary->reason);
    tel->backend_code = static_cast<int>(summary->backend_used);
    tel->has_inference = true;
}

int run_bridge_nonblocking_mode(uint16_t port, uint32_t steps_per_frame) {
    CombatBridgeEnv env;
    gamebot::NonBlockingBridgeServer server;
    if (!server.start(port, "127.0.0.1", true)) {
        std::fprintf(stderr, "NonBlockingBridgeServer failed to start\n");
        return 1;
    }
    for (;;) {
        gamebot::PollStatus st = gamebot::PollStatus::Idle;
        const uint32_t ran = server.poll_up_to(env, steps_per_frame, &st);
        if (st == gamebot::PollStatus::Closed && server.total_steps() > 0) {
            return 0;
        }
        if (st == gamebot::PollStatus::Error) {
            return 1;
        }
        if (ran == 0) {
            Sleep(1);
        }
    }
}

int run_bridge_visual_mode(
    uint16_t port,
    uint32_t steps_per_frame,
    int smoke_frames,
    const std::string& capture_bmp
) {
    CombatBridgeEnv env;
    env.reset(101);

    gamebot::NonBlockingBridgeServer server;
    if (!server.start(port, "127.0.0.1", true)) {
        std::fprintf(stderr, "NonBlockingBridgeServer failed to start\n");
        return 1;
    }

    hades_gui::HadesWindow win;
    if (!win.create("Hades Bench — Treinamento PPO ao Vivo (Bridge Nao-Bloqueante)")) {
        std::fprintf(stderr, "failed to create visual bridge window\n");
        return 1;
    }

    hades_gui::LiveTelemetry tel;
    tel.is_training_bridge = true;
    tel.mode_badge = "TREINAMENTO PPO AO VIVO";
    tel.bridge_port = server.port();
    tel.status_line = "Engine C++ rodando em modo nao-bloqueante; pronta para treino.";

    int frame = 0;
    while (win.pump_messages()) {
        auto& inp = win.input();
        if (inp.request_reset) {
            inp.request_reset = false;
            env.reset(101u + static_cast<uint64_t>(frame));
            tel.push_event("Reset manual da camara de treino");
        }
        if (inp.request_spawn_enemy) {
            inp.request_spawn_enemy = false;
            if (env.chamber.spawn_extra_enemy()) {
                tel.push_event("[F] Inimigo extra adicionado durante o treino");
            }
        }
        if (inp.request_barrage) {
            inp.request_barrage = false;
            env.chamber.fire_hazard_barrage();
            tel.push_event("[G] Rajada de projeteis disparada");
        }

        int32_t dummy_hero_disc = 0;
        std::array<float, 4> dummy_hero_cont{{0.0f, 0.0f, 1.0f, 0.0f}};
        bool dummy_hero_ovr = false;
        win.sample_realtime_controls(
            env.chamber,
            env.active_enemy_override,
            dummy_hero_disc,
            dummy_hero_cont,
            dummy_hero_ovr);

        if (!inp.paused) {
            const uint32_t cap = std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(steps_per_frame) * inp.speed_mult)));
            gamebot::PollStatus st = gamebot::PollStatus::Idle;
            const uint32_t stepped = server.poll_up_to(env, cap, &st);
            if (stepped > 0) {
                tel.continuous_cmd = env.last_continuous;
                tel.last_action = env.last_discrete;
                tel.last_reward = env.last_reward;
            }
            if (st == gamebot::PollStatus::Closed && server.total_steps() > 0 && smoke_frames <= 0) {
                tel.status_line = "Cliente Python desconectou; aguardando nova sessao ou fechar janela.";
            }
        }

        tel.bridge_connected = server.is_connected();
        tel.bridge_steps = server.total_steps();
        tel.run_index = static_cast<int>(server.total_steps() / 120u) + 1;
        win.render(env.chamber, tel);

        if (inp.request_save_bmp) {
            inp.request_save_bmp = false;
            if (!capture_bmp.empty()) {
                win.save_bmp(capture_bmp);
            }
        }

        ++frame;
        if (smoke_frames > 0 && frame >= smoke_frames) {
            if (!capture_bmp.empty()) {
                win.save_bmp(capture_bmp);
            }
            break;
        }
        Sleep(16);
    }

    server.stop();
    return 0;
}

int run_play_mode(
    const std::string& combat_manifest,
    const std::string& build_manifest,
    const std::string& dylib_path,
    const std::string& combat_log,
    const std::string& build_log,
    uint64_t seed,
    bool initial_stochastic,
    float temperature,
    int smoke_frames,
    const std::string& capture_bmp
) {
    if (!combat_log.empty()) std::remove(combat_log.c_str());
    if (!build_log.empty()) std::remove(build_log.c_str());

    hades_gui::LiveTelemetry tel;
    BotRuntimeHandle* combat_greedy = create_ffi_runtime(
        combat_manifest, dylib_path, !combat_log.empty(), combat_log, false, 1.0f, &telemetry_cb, &tel);
    BotRuntimeHandle* combat_stoch = create_ffi_runtime(
        combat_manifest, dylib_path, true, "", true, temperature, &telemetry_cb, &tel);
    BotRuntimeHandle* build_h = create_ffi_runtime(
        build_manifest, dylib_path, !build_log.empty(), build_log, false, 1.0f, nullptr, nullptr);

    hades_gui::HadesWindow win;
    if (!win.create("Hades Bench — Janela Interativa (Humano vs Bot)")) {
        std::fprintf(stderr, "failed to create interactive play window\n");
        bot_runtime_destroy(combat_greedy);
        bot_runtime_destroy(combat_stoch);
        bot_runtime_destroy(build_h);
        return 1;
    }

    win.input().stochastic = initial_stochastic;

    hades::BuildDraftState draft;
    hades::CombatChamber chamber;
    std::vector<std::string> build_contexts;
    std::vector<std::string> combat_contexts;

    uint64_t global_tick = 0;
    int run_idx = 0;
    int build_overlay_frames = 0;
    float sim_accum = 0.0f;
    bool in_combat = false;

    auto perform_build_step = [&](int screen_idx) {
        int rerolls_here = 0;
        int32_t chosen_opt = 0;
        for (;;) {
            const auto b_obs = draft.build_obs();
            const auto b_mask = draft.action_mask();
            const uint64_t aid = 0;
            BotDecisionSummaryC b_sum{};
            BotStatus st = bot_runtime_step_batch(
                build_h,
                static_cast<uint64_t>(run_idx * 16 + screen_idx * 3 + rerolls_here),
                &aid,
                b_obs.data(),
                b_obs.size(),
                b_mask.data(),
                b_mask.size(),
                1,
                &chosen_opt,
                1,
                nullptr,
                0,
                &b_sum,
                1);
            if (st != BOT_STATUS_OK || chosen_opt < 0 || chosen_opt >= 4 || b_mask[static_cast<size_t>(chosen_opt)] != 1) {
                chosen_opt = 0;
            }
            if (!build_log.empty()) {
                build_contexts.push_back(draft.json_context());
            }

            if (chosen_opt == 3 && !draft.is_shop && draft.chamber > 0 && draft.build.rerolls > 0 && rerolls_here < 2) {
                draft.build.rerolls -= 1;
                rerolls_here += 1;
                draft.generate_boon_or_shop(draft.chamber);
                continue;
            }
            break;
        }

        tel.build_overlay_active = true;
        tel.build_screen_title = (draft.chamber == 0)
                                     ? "ESCOLHA DE ARMA (Build Bot)"
                                     : (draft.is_shop ? "LOJA DE CARONTE (Build Bot)" : "BENCAO DOS DEUSES (Build Bot)");
        tel.build_offers = draft.current_offers;
        tel.build_chosen_idx = (chosen_opt < 3) ? chosen_opt : -1;
        tel.build_rerolls_used = rerolls_here;

        if (chosen_opt < 3) {
            const auto& chosen = draft.current_offers[static_cast<size_t>(chosen_opt)];
            draft.build.apply_offer(chosen);
            char ev[160];
            std::snprintf(ev, sizeof(ev), "Build Cam %d: %s", screen_idx + 1, chosen.name.c_str());
            tel.push_event(ev);
        } else {
            tel.push_event("Build: Economizou ouro na Loja de Caronte");
        }

        const uint64_t ch_seed = (seed + static_cast<uint64_t>(run_idx) * 101u) * 31u + static_cast<uint64_t>(screen_idx + 1);
        chamber.reset(ch_seed, screen_idx + 1, draft.build);
        win.input().controlled_enemy = 0;
        build_overlay_frames = (screen_idx == 0) ? 14 : 26;
        in_combat = false;
    };

    auto start_new_run = [&]() {
        run_idx += 1;
        const uint64_t ep_seed = seed + static_cast<uint64_t>(run_idx - 1) * 101u;
        draft.reset(ep_seed);
        tel.run_index = run_idx;
        tel.run_dmg_dealt = 0.0f;
        tel.run_dmg_taken = 0.0f;
        tel.run_dodges = 0;
        tel.status_line = "Run iniciada: Build Bot escolhendo equipamento...";
        perform_build_step(0);
    };

    start_new_run();

    int frame = 0;
    while (win.pump_messages()) {
        auto& inp = win.input();
        if (inp.request_toggle_stochastic) {
            inp.request_toggle_stochastic = false;
            inp.stochastic = !inp.stochastic;
            tel.push_event(inp.stochastic ? "[T] Politica alterada -> Estocastica" : "[T] Politica alterada -> Greedy");
        }
        if (inp.request_reset) {
            inp.request_reset = false;
            tel.push_event("[R] Run reiniciada pelo usuario");
            start_new_run();
        }
        if (inp.request_spawn_enemy && in_combat) {
            inp.request_spawn_enemy = false;
            if (chamber.spawn_extra_enemy()) {
                tel.push_event("[F] Inimigo extra spawnado na arena!");
            }
        } else {
            inp.request_spawn_enemy = false;
        }
        if (inp.request_barrage && in_combat) {
            inp.request_barrage = false;
            chamber.fire_hazard_barrage();
            tel.push_event("[G] Rajada de projeteis lancada contra o bot!");
        } else {
            inp.request_barrage = false;
        }

        if (!inp.paused) {
            if (!in_combat) {
                build_overlay_frames -= 1;
                if (build_overlay_frames <= 0) {
                    tel.build_overlay_active = false;
                    in_combat = true;
                    tel.status_line = "Em combate! Use [1] Observar, [2] Controlar Inimigo ou [3] Heroi.";
                }
            } else {
                // Target ~20 sim ticks/sec scaled by speed_mult at ~60 FPS
                sim_accum += 0.34f * inp.speed_mult;
                const int max_substeps = 6;
                int ran = 0;
                while (sim_accum >= 1.0f && ran < max_substeps) {
                    sim_accum -= 1.0f;
                    ++ran;

                    hades::EnemyControlOverride enemy_ovr;
                    int32_t human_disc = 0;
                    std::array<float, 4> human_cont{{0.0f, 0.0f, 1.0f, 0.0f}};
                    bool human_hero = false;
                    win.sample_realtime_controls(chamber, enemy_ovr, human_disc, human_cont, human_hero);

                    const auto obs = chamber.build_obs();
                    const auto mask = chamber.action_mask();
                    std::copy(mask.begin(), mask.end(), tel.last_mask.begin());

                    int32_t act = human_disc;
                    float cont[4] = {human_cont[0], human_cont[1], human_cont[2], human_cont[3]};

                    if (!human_hero) {
                        const uint64_t aid = 0;
                        int32_t out_disc[1] = {0};
                        float out_cont[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        BotDecisionSummaryC sum{};
                        BotRuntimeHandle* active_h = inp.stochastic ? combat_stoch : combat_greedy;
                        BotStatus st = bot_runtime_step_batch(
                            active_h,
                            global_tick,
                            &aid,
                            obs.data(),
                            obs.size(),
                            mask.data(),
                            mask.size(),
                            1,
                            out_disc,
                            1,
                            out_cont,
                            4,
                            &sum,
                            1);
                        if (st == BOT_STATUS_OK) {
                            act = (out_disc[0] >= 0 && out_disc[0] < 6 && mask[static_cast<size_t>(out_disc[0])] == 1)
                                      ? out_disc[0]
                                      : 0;
                            for (int k = 0; k < 4; ++k) {
                                cont[k] = out_cont[k];
                            }
                            if (!inp.stochastic && !combat_log.empty()) {
                                static const char* kActLabels[6] = {"none", "attack", "special", "cast", "dash", "call"};
                                combat_contexts.push_back(combat_json_context(chamber, kActLabels[act]));
                            }
                        }
                    } else {
                        tel.last_action = act;
                        tel.chosen_prob = 1.0f;
                        tel.entropy = 0.0f;
                        tel.has_inference = true;
                    }

                    for (int k = 0; k < 4; ++k) {
                        tel.continuous_cmd[static_cast<size_t>(k)] = cont[k];
                    }

                    const auto step_res = chamber.step_with_overrides(
                        act,
                        cont,
                        (enemy_ovr.enemy_index >= 0) ? &enemy_ovr : nullptr);
                    tel.run_dmg_dealt += step_res.dmg_dealt;
                    tel.run_dmg_taken += step_res.dmg_taken;
                    tel.run_dodges += step_res.dodged_hits;
                    global_tick += 1;

                    if (step_res.cleared || step_res.dead || chamber.tick >= hades::MAX_CHAMBER_TICKS) {
                        draft.build.hp = chamber.build.hp;
                        if (step_res.cleared) {
                            draft.build.gold += 35;
                            char ev[128];
                            std::snprintf(ev, sizeof(ev), "Camara %d/%d LIMPA! (+35g)", chamber.chamber_idx, hades::NUM_CHAMBERS);
                            tel.push_event(ev);
                            if (chamber.chamber_idx >= hades::NUM_CHAMBERS) {
                                tel.full_clears += 1;
                                tel.push_event(">>> RUN COMPLETA (5/5 CAMARAS)! <<<");
                                start_new_run();
                            } else {
                                const int next_screen = chamber.chamber_idx; // 1..4
                                draft.generate_boon_or_shop(next_screen + 1);
                                perform_build_step(next_screen);
                            }
                        } else {
                            tel.push_event("Heroi derrotado! Iniciando nova run...");
                            start_new_run();
                        }
                        break;
                    }
                }
            }
        }

        win.render(chamber, tel);
        if (inp.request_save_bmp) {
            inp.request_save_bmp = false;
            if (!capture_bmp.empty()) {
                win.save_bmp(capture_bmp);
            }
        }

        ++frame;
        if (smoke_frames > 0 && frame >= smoke_frames) {
            if (!capture_bmp.empty()) {
                win.save_bmp(capture_bmp);
            }
            break;
        }
        Sleep(16);
    }

    bot_runtime_destroy(combat_greedy);
    bot_runtime_destroy(combat_stoch);
    bot_runtime_destroy(build_h);

    enrich_jsonl_with_contexts(combat_log, combat_contexts);
    enrich_jsonl_with_contexts(build_log, build_contexts);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode;
    std::string combat_manifest;
    std::string build_manifest;
    std::string dylib_path;
    std::string combat_log;
    std::string build_log;
    std::string capture_bmp;
    int episodes = 30;
    uint64_t seed = 42;
    uint16_t port = 0;
    uint32_t steps_per_frame = 8;
    int smoke_frames = 0;
    bool stochastic = false;
    float temperature = 1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (flag == "--mode") mode = next_arg();
        else if (flag == "--combat-manifest") combat_manifest = next_arg();
        else if (flag == "--build-manifest") build_manifest = next_arg();
        else if (flag == "--dylib") dylib_path = next_arg();
        else if (flag == "--combat-log") combat_log = next_arg();
        else if (flag == "--build-log") build_log = next_arg();
        else if (flag == "--capture-bmp") capture_bmp = next_arg();
        else if (flag == "--episodes") episodes = std::stoi(next_arg());
        else if (flag == "--seed") seed = std::stoull(next_arg());
        else if (flag == "--port") port = static_cast<uint16_t>(std::stoul(next_arg()));
        else if (flag == "--steps-per-frame") steps_per_frame = static_cast<uint32_t>(std::stoul(next_arg()));
        else if (flag == "--smoke-frames") smoke_frames = std::stoi(next_arg());
        else if (flag == "--stochastic") stochastic = true;
        else if (flag == "--temperature") temperature = std::stof(next_arg());
        else {
            std::fprintf(stderr, "unknown flag: %s\n", flag.c_str());
            return 2;
        }
    }

    if (mode == "test") {
        return run_self_tests();
    }
    if (mode == "bridge-combat") {
        CombatBridgeEnv env;
        return gamebot::BridgeServer::serve_stdio_ready(env);
    }
    if (mode == "bridge-nonblocking") {
        return run_bridge_nonblocking_mode(port, steps_per_frame);
    }
    if (mode == "bridge-visual") {
        return run_bridge_visual_mode(port, steps_per_frame, smoke_frames, capture_bmp);
    }
    if (mode == "play") {
        if (combat_manifest.empty() || build_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest and --build-manifest required for play\n");
            return 2;
        }
        return run_play_mode(
            combat_manifest,
            build_manifest,
            dylib_path,
            combat_log,
            build_log,
            seed,
            stochastic,
            temperature,
            smoke_frames,
            capture_bmp);
    }
    if (mode == "bridge-build") {
        if (combat_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest required for bridge-build\n");
            return 2;
        }
        BotRuntimeHandle* combat_h = create_ffi_runtime(combat_manifest, dylib_path, false, "");
        BuildBridgeEnv env(combat_h);
        int rc = gamebot::BridgeServer::serve_stdio_ready(env);
        bot_runtime_destroy(combat_h);
        return rc;
    }
    if (mode == "eval") {
        if (combat_manifest.empty() || build_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest and --build-manifest required for eval\n");
            return 2;
        }
        if (!combat_log.empty()) std::remove(combat_log.c_str());
        if (!build_log.empty()) std::remove(build_log.c_str());

        BotRuntimeHandle* combat_h = create_ffi_runtime(combat_manifest, dylib_path, !combat_log.empty(), combat_log);
        BotRuntimeHandle* build_h = create_ffi_runtime(build_manifest, dylib_path, !build_log.empty(), build_log);

        std::vector<std::string> build_contexts;
        std::vector<std::string> combat_contexts;

        // Run Full SDK (note: record combat_log only for first 3 runs by toggling or passing separate handle)
        // To keep combat_log concise (~300-600 lines) while evaluating 30 full runs, run 3 logged runs then 27 unlogged runs if needed:
        BotRuntimeHandle* combat_eval_only = create_ffi_runtime(combat_manifest, dylib_path, false, "");

        const int logged_eps = std::min(3, episodes);
        EvalAggregate full_logged = evaluate_config(
            logged_eps, seed, combat_h, build_h, false, false, &build_contexts, &combat_contexts, logged_eps
        );
        EvalAggregate full_rest = evaluate_config(
            episodes - logged_eps,
            seed + static_cast<uint64_t>(logged_eps) * 101u,
            combat_eval_only,
            build_h,
            false,
            false,
            &build_contexts,
            nullptr,
            0
        );
        EvalAggregate full_sdk{
            full_logged.full_clears + full_rest.full_clears,
            full_logged.total_chambers + full_rest.total_chambers,
            full_logged.sum_final_hp + full_rest.sum_final_hp,
            full_logged.sum_dmg_dealt + full_rest.sum_dmg_dealt,
            full_logged.sum_dodges + full_rest.sum_dodges,
            full_logged.sum_infer_us + full_rest.sum_infer_us,
            full_logged.infer_calls + full_rest.infer_calls,
        };

        EvalAggregate ablation = evaluate_config(
            episodes, seed, combat_eval_only, nullptr, false, true, nullptr, nullptr, 0
        );
        EvalAggregate baseline = evaluate_config(
            episodes, seed, nullptr, nullptr, true, true, nullptr, nullptr, 0
        );

        bot_runtime_destroy(combat_h);
        bot_runtime_destroy(combat_eval_only);
        bot_runtime_destroy(build_h);

        enrich_jsonl_with_contexts(build_log, build_contexts);
        enrich_jsonl_with_contexts(combat_log, combat_contexts);

        auto print_row = [episodes](const char* name, const EvalAggregate& a) {
            const double ep = static_cast<double>(episodes);
            const double clear_pct = 100.0 * static_cast<double>(a.full_clears) / ep;
            const double avg_ch = static_cast<double>(a.total_chambers) / ep;
            const double avg_hp = a.sum_final_hp / ep;
            const double avg_dmg = a.sum_dmg_dealt / ep;
            const double avg_dodge = a.sum_dodges / ep;
            const double avg_us = (a.infer_calls > 0) ? (a.sum_infer_us / static_cast<double>(a.infer_calls)) : 0.0;
            std::printf(
                "| %-32s | %5.1f%% | %8.2f | %7.1f | %8.1f | %7.2f | %8.1f |\n",
                name, clear_pct, avg_ch, avg_hp, avg_dmg, avg_dodge, avg_us
            );
        };

        std::printf("\n=== Hades Bench C++ Evaluation (%d runs of 5 chambers) ===\n", episodes);
        std::printf("| Configuration                    | Clears | Chambers | Mean HP | Mean Dmg | Dodges  | Infer us |\n");
        std::printf("|----------------------------------|--------|----------|---------|----------|---------|----------|\n");
        print_row("Full SDK (combat_bot + build_bot)", full_sdk);
        print_row("Ablation (combat_bot + RndBuild)", ablation);
        print_row("Baseline (RndCombat + RndBuild)", baseline);

        const bool beats_baseline = full_sdk.total_chambers > baseline.total_chambers &&
                                    full_sdk.full_clears >= baseline.full_clears &&
                                    full_sdk.sum_final_hp > baseline.sum_final_hp;
        return beats_baseline ? 0 : 1;
    }

    std::fprintf(
        stderr,
        "usage: hades_bench --mode <test|bridge-combat|bridge-build|bridge-nonblocking|bridge-visual|play|eval>\n");
    return 2;
}
