#include "gamebot.h"
#include "gamebot_bridge.hpp"
#include "hades_sim.hpp"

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
        return make_snapshot(0.0f, false, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& continuous
    ) override {
        const auto res = chamber.step(discrete[0], continuous.data());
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
    const std::string& jsonl_path
) {
    BotRuntimeConfigC cfg = bot_runtime_default_config();
    cfg.enable_directml = false;
    cfg.inspect_level = inspect_full ? BOT_INSPECT_LEVEL_C_FULL_DISTRIBUTION : BOT_INSPECT_LEVEL_C_OFF;
    cfg.top_k = 4;
    cfg.ort_dylib_path = dylib_path.empty() ? nullptr : dylib_path.c_str();
    cfg.jsonl_log_path = jsonl_path.empty() ? nullptr : jsonl_path.c_str();

    BotRuntimeHandle* handle = nullptr;
    BotStatus st = bot_runtime_create(manifest_path.c_str(), &cfg, nullptr, nullptr, &handle);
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

    std::printf("hades_bench C++ unit tests passed (7/7 invariants)\n");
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
    int episodes = 30;
    uint64_t seed = 42;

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
        else if (flag == "--episodes") episodes = std::stoi(next_arg());
        else if (flag == "--seed") seed = std::stoull(next_arg());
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

    std::fprintf(stderr, "usage: hades_bench --mode <test|bridge-combat|bridge-build|eval>\n");
    return 2;
}
