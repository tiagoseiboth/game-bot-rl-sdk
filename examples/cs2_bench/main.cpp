#include "gamebot.h"
#include "gamebot_bridge.hpp"
#include "cs2_sim.hpp"
#include "cs2_gui.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string combat_spec_json() {
    return R"({
        "obs_dim": 64,
        "action_spec": {
            "kind": "Hybrid",
            "discrete_branches": [8],
            "continuous_dim": 4,
            "low": [-1.0, -1.0, -1.0, -1.0],
            "high": [1.0, 1.0, 1.0, 1.0]
        },
        "action_labels": ["hold_or_move", "fire", "walk_steady", "reload", "throw_smoke", "throw_flash", "throw_he", "plant_or_defuse"],
        "default_safe_action": { "discrete": [0], "continuous": [0.0, 0.0, 0.0, 0.0] }
    })";
}

std::string buy_spec_json() {
    return R"({
        "obs_dim": 24,
        "action_spec": { "kind": "Discrete", "n": 6 },
        "action_labels": ["eco_save", "pistol_armor", "smg_force", "rifle_half", "rifle_full", "awp_buy"],
        "default_safe_action": { "discrete": [0], "continuous": [] }
    })";
}

// 2-agent per-side bridge env (alternates T vs CT per episode seed)
struct CS2CombatBridgeEnv final : public gamebot::BridgeGameEnv {
    cs2::CS2Arena arena;
    std::mt19937_64 rng{0};
    int controlled_team = 0; // 0=T, 1=CT
    cs2::OperatorOverride active_human_override{};
    std::array<float, 4> last_continuous{{0.0f, 0.0f, 1.0f, 0.0f}};
    int32_t last_discrete = 0;
    float last_reward = 0.0f;

    std::string spec_json() const override { return combat_spec_json(); }
    uint32_t obs_dim() const override { return cs2::COMBAT_OBS_DIM; }
    uint32_t mask_size() const override { return 8; }
    uint32_t discrete_branches() const override { return 1; }
    uint32_t continuous_dim() const override { return 4; }

    gamebot::StepSnapshot reset(uint64_t seed) override {
        rng.seed(seed);
        controlled_team = static_cast<int>(seed % 2u);
        std::uniform_int_distribution<int> w_dist(0, 4);
        std::uniform_int_distribution<int> arm_dist(0, 1);
        std::array<int, 4> wps{};
        std::array<float, 4> armors{};
        std::array<uint8_t, 4> utils{};
        for (int i = 0; i < 4; ++i) {
            int w = w_dist(rng);
            if (i < 2 && w == 3) w = 2; // AK for T
            if (i >= 2 && w == 2) w = 3; // M4 for CT
            wps[static_cast<size_t>(i)] = w;
            armors[static_cast<size_t>(i)] = (arm_dist(rng) == 1) ? 100.0f : 50.0f;
            utils[static_cast<size_t>(i)] = (i >= 2) ? 15u : 7u;
        }
        arena.reset_round(seed + 31u, wps, armors, utils, 1);
        last_reward = 0.0f;
        return make_snapshot(0.0f, 0.0f, false, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& continuous
    ) override {
        std::array<int32_t, 4> d_all{};
        std::array<std::array<float, 4>, 4> c_all{};
        for (int i = 0; i < 4; ++i) {
            arena.compute_scripted_action(i, d_all[static_cast<size_t>(i)], c_all[static_cast<size_t>(i)]);
        }

        const int base = (controlled_team == 0) ? 0 : 2;
        for (int slot = 0; slot < 2; ++slot) {
            const size_t ai = static_cast<size_t>(base + slot);
            d_all[ai] = discrete[static_cast<size_t>(slot)];
            for (size_t k = 0; k < 4; ++k) {
                c_all[ai][k] = continuous[static_cast<size_t>(slot * 4) + k];
            }
        }
        last_discrete = d_all[static_cast<size_t>(base)];
        last_continuous = c_all[static_cast<size_t>(base)];

        const cs2::OperatorOverride* ovr =
            (active_human_override.agent_idx >= 0) ? &active_human_override : nullptr;
        const auto res = arena.step_all(d_all, c_all, ovr);

        const float r0 = res.rewards[static_cast<size_t>(base)];
        const float r1 = res.rewards[static_cast<size_t>(base + 1)];
        last_reward = 0.5f * (r0 + r1);
        const bool truncated = !res.round_over && arena.tick >= cs2::MAX_ROUND_TICKS;
        return make_snapshot(r0, r1, res.round_over, truncated);
    }

private:
    gamebot::StepSnapshot make_snapshot(float r0, float r1, bool terminated, bool truncated) const {
        gamebot::StepSnapshot s;
        s.agent_ids = {0, 1};
        const int base = (controlled_team == 0) ? 0 : 2;
        for (int slot = 0; slot < 2; ++slot) {
            const auto obs = arena.build_obs(base + slot);
            s.obs.insert(s.obs.end(), obs.begin(), obs.end());
            const auto mask = arena.action_mask(base + slot);
            s.masks.insert(s.masks.end(), mask.begin(), mask.end());
        }
        s.rewards = {r0, r1};
        const uint8_t term_b = static_cast<uint8_t>(terminated ? 1 : 0);
        const uint8_t trunc_b = static_cast<uint8_t>(truncated ? 1 : 0);
        s.terminated = {term_b, term_b};
        s.truncated = {trunc_b, trunc_b};
        return s;
    }
};

// 4-agent full self-play bridge env
struct CS2SelfPlayBridgeEnv final : public gamebot::BridgeGameEnv {
    cs2::CS2Arena arena;
    std::string spec_json() const override { return combat_spec_json(); }
    uint32_t obs_dim() const override { return cs2::COMBAT_OBS_DIM; }
    uint32_t mask_size() const override { return 8; }
    uint32_t discrete_branches() const override { return 1; }
    uint32_t continuous_dim() const override { return 4; }

    gamebot::StepSnapshot reset(uint64_t seed) override {
        arena.reset_round(seed + 13u, {2, 2, 3, 3}, {100.0f, 100.0f, 100.0f, 100.0f}, {7u, 7u, 15u, 15u}, 1);
        return make_snapshot({0.0f, 0.0f, 0.0f, 0.0f}, false, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& continuous
    ) override {
        std::array<int32_t, 4> d_all{};
        std::array<std::array<float, 4>, 4> c_all{};
        for (size_t i = 0; i < 4; ++i) {
            d_all[i] = discrete[i];
            for (size_t k = 0; k < 4; ++k) {
                c_all[i][k] = continuous[i * 4 + k];
            }
        }
        const auto res = arena.step_all(d_all, c_all, nullptr);
        const bool truncated = !res.round_over && arena.tick >= cs2::MAX_ROUND_TICKS;
        return make_snapshot(res.rewards, res.round_over, truncated);
    }

private:
    gamebot::StepSnapshot make_snapshot(const std::array<float, 4>& rw, bool terminated, bool truncated) const {
        gamebot::StepSnapshot s;
        s.agent_ids = {0, 1, 2, 3};
        for (int i = 0; i < 4; ++i) {
            const auto obs = arena.build_obs(i);
            s.obs.insert(s.obs.end(), obs.begin(), obs.end());
            const auto mask = arena.action_mask(i);
            s.masks.insert(s.masks.end(), mask.begin(), mask.end());
        }
        s.rewards.assign(rw.begin(), rw.end());
        const uint8_t tb = static_cast<uint8_t>(terminated ? 1 : 0);
        const uint8_t trb = static_cast<uint8_t>(truncated ? 1 : 0);
        s.terminated = {tb, tb, tb, tb};
        s.truncated = {trb, trb, trb, trb};
        return s;
    }
};

struct RoundSimSummary {
    int winner_team = 1;
    bool bomb_planted = false;
    bool bomb_exploded = false;
    int kills_t = 0;
    int kills_ct = 0;
    int hs_t = 0;
    int hs_ct = 0;
    float dmg_t = 0.0f;
    float dmg_ct = 0.0f;
    int plants = 0;
    int defuses = 0;
    double sum_infer_us = 0.0;
    int infer_calls = 0;
    std::array<bool, 4> alive_end{{true, true, true, true}};
};

std::string combat_json_context(const cs2::CS2Arena& arena, int agent_idx, const char* act_label) {
    const auto& op = arena.ops[static_cast<size_t>(agent_idx)];
    const auto& wpn = cs2::weapons()[static_cast<size_t>(op.weapon_id)];
    std::ostringstream oss;
    oss << "{\"game\":\"Counter-Strike 2\",\"round\":" << arena.round_number
        << ",\"side\":\"" << (op.team == 0 ? "T" : "CT")
        << "\",\"hp\":" << static_cast<int>(op.hp)
        << ",\"weapon\":\"" << wpn.name
        << "\",\"bomb_planted\":" << (arena.bomb_planted ? "true" : "false")
        << ",\"chosen_label\":\"" << act_label << "\"}";
    return oss.str();
}

RoundSimSummary simulate_round(
    cs2::CS2Arena& arena,
    BotRuntimeHandle* combat_handle,
    uint64_t seed,
    int round_num,
    int bot_team, // 0=T, 1=CT, -1=both random
    const std::array<int, 4>& weapons,
    const std::array<float, 4>& armors,
    const std::array<uint8_t, 4>& utils,
    std::mt19937_64& rng,
    bool random_bot,
    std::vector<std::string>* out_combat_contexts
) {
    RoundSimSummary sum;
    arena.reset_round(seed, weapons, armors, utils, round_num);

    static const char* kActLabels[8] = {
        "hold_or_move", "fire", "walk_steady", "reload", "throw_smoke", "throw_flash", "throw_he", "plant_or_defuse"};

    const uint64_t aids[2] = {0, 1};
    int32_t out_disc[2] = {0, 0};
    float out_cont[8] = {0};
    BotDecisionSummaryC sums[2]{};
    bool prev_planted = false;

    for (int t = 0; t < cs2::MAX_ROUND_TICKS; ++t) {
        std::array<int32_t, 4> d_all{};
        std::array<std::array<float, 4>, 4> c_all{};
        for (int i = 0; i < 4; ++i) {
            arena.compute_scripted_action(i, d_all[static_cast<size_t>(i)], c_all[static_cast<size_t>(i)]);
        }

        const int base = (bot_team == 1) ? 2 : 0;
        if (!random_bot && combat_handle != nullptr) {
            std::array<float, cs2::COMBAT_OBS_DIM * 2> batch_obs{};
            std::array<uint8_t, 16> batch_mask{};
            for (int slot = 0; slot < 2; ++slot) {
                const auto ob = arena.build_obs(base + slot);
                const auto mk = arena.action_mask(base + slot);
                std::copy(ob.begin(), ob.end(), batch_obs.begin() + slot * static_cast<int>(cs2::COMBAT_OBS_DIM));
                std::copy(mk.begin(), mk.end(), batch_mask.begin() + slot * 8);
            }
            BotStatus st = bot_runtime_step_batch(
                combat_handle,
                static_cast<uint64_t>(round_num * 500 + t),
                aids,
                batch_obs.data(),
                batch_obs.size(),
                batch_mask.data(),
                batch_mask.size(),
                2,
                out_disc,
                2,
                out_cont,
                8,
                sums,
                2);
            if (st != BOT_STATUS_OK) {
                char err[256] = {0};
                bot_runtime_last_error(err, sizeof(err));
                std::fprintf(stderr, "cs2 combat step_batch error (%d): %s\n", static_cast<int>(st), err);
                std::exit(1);
            }
            sum.sum_infer_us += static_cast<double>(sums[0].latency_us);
            sum.infer_calls += 1;

            for (int slot = 0; slot < 2; ++slot) {
                const size_t ai = static_cast<size_t>(base + slot);
                if (!arena.ops[ai].alive) continue;
                int32_t act = out_disc[slot];
                if (act < 0 || act >= 8 || batch_mask[static_cast<size_t>(slot * 8 + act)] != 1) {
                    act = 0;
                }
                d_all[ai] = act;
                for (int k = 0; k < 4; ++k) {
                    c_all[ai][static_cast<size_t>(k)] = out_cont[slot * 4 + k];
                }
            }
            if (out_combat_contexts != nullptr) {
                for (int slot = 0; slot < 2; ++slot) {
                    out_combat_contexts->push_back(
                        combat_json_context(arena, base + slot, kActLabels[d_all[static_cast<size_t>(base + slot)]]));
                }
            }
        } else if (random_bot) {
            for (int slot = 0; slot < 2; ++slot) {
                const size_t ai = static_cast<size_t>(base + slot);
                if (!arena.ops[ai].alive) continue;
                const auto mk = arena.action_mask(base + slot);
                std::vector<int32_t> legal;
                for (int32_t k = 0; k < 8; ++k) {
                    if (mk[static_cast<size_t>(k)] == 1) legal.push_back(k);
                }
                std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                d_all[ai] = legal[pick(rng)];
                for (int k = 0; k < 4; ++k) c_all[ai][static_cast<size_t>(k)] = u(rng);
            }
        }

        const auto step_res = arena.step_all(d_all, c_all, nullptr);
        sum.kills_t += step_res.kills[0] + step_res.kills[1];
        sum.kills_ct += step_res.kills[2] + step_res.kills[3];
        sum.hs_t += step_res.headshots[0] + step_res.headshots[1];
        sum.hs_ct += step_res.headshots[2] + step_res.headshots[3];
        sum.dmg_t += step_res.dmg_dealt[0] + step_res.dmg_dealt[1];
        sum.dmg_ct += step_res.dmg_dealt[2] + step_res.dmg_dealt[3];
        if (!prev_planted && arena.bomb_planted) {
            prev_planted = true;
            sum.plants += 1;
        }
        if (step_res.end_reason == 3) {
            sum.defuses += 1;
        }
        if (step_res.round_over) {
            sum.winner_team = step_res.winner_team;
            break;
        }
    }

    if (arena.winner_team < 0) {
        sum.winner_team = 1;
    }
    sum.bomb_planted = arena.bomb_planted;
    sum.bomb_exploded = arena.bomb_exploded;
    for (size_t i = 0; i < 4; ++i) {
        sum.alive_end[i] = arena.ops[i].alive;
    }
    return sum;
}

struct CS2BuyBridgeEnv final : public gamebot::BridgeGameEnv {
    BotRuntimeHandle* combat_handle = nullptr;
    cs2::CS2EconomyState econ;
    cs2::CS2Arena arena;
    std::mt19937_64 rng{0};
    uint64_t ep_seed = 0;

    explicit CS2BuyBridgeEnv(BotRuntimeHandle* handle) : combat_handle(handle) {}

    std::string spec_json() const override { return buy_spec_json(); }
    uint32_t obs_dim() const override { return cs2::BUY_OBS_DIM; }
    uint32_t mask_size() const override { return 6; }
    uint32_t discrete_branches() const override { return 1; }
    uint32_t continuous_dim() const override { return 0; }

    gamebot::StepSnapshot reset(uint64_t seed) override {
        ep_seed = seed;
        rng.seed(seed);
        econ.reset(seed, static_cast<int>(seed % 2u));
        return make_snapshot(0.0f, false);
    }

    gamebot::StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& /*continuous*/
    ) override {
        const auto mask = econ.action_mask();
        int32_t act = discrete[0];
        if (act < 0 || act >= 6 || mask[static_cast<size_t>(act)] != 1) {
            act = 0;
        }

        const int bot_team = econ.controlled_team;
        const int opp_team = 1 - bot_team;
        float reward = econ.apply_buy(bot_team, act);
        econ.apply_buy(opp_team, econ.choose_heuristic_buy(opp_team));

        const auto rsum = simulate_round(
            arena,
            combat_handle,
            ep_seed * 37u + static_cast<uint64_t>(econ.round),
            econ.round,
            bot_team,
            econ.loadout_weapons,
            econ.loadout_armors,
            econ.loadout_utils,
            rng,
            false,
            nullptr);

        const bool won = (rsum.winner_team == bot_team);
        const int my_kills = (bot_team == 0) ? rsum.kills_t : rsum.kills_ct;
        const float my_dmg = (bot_team == 0) ? rsum.dmg_t : rsum.dmg_ct;
        reward += won ? 1.5f : -1.2f;
        reward += 0.25f * static_cast<float>(my_kills) + 0.005f * my_dmg;

        econ.settle_round(rsum.winner_team, rsum.bomb_planted, rsum.bomb_exploded, my_kills, rsum.alive_end);
        const bool finished = (econ.round > cs2::NUM_MATCH_ROUNDS);
        if (finished) {
            const int my_score = (bot_team == 0) ? econ.score_t : econ.score_ct;
            const int opp_score = (bot_team == 0) ? econ.score_ct : econ.score_t;
            if (my_score > opp_score) reward += 2.0f;
            else if (my_score < opp_score) reward -= 1.5f;
        }
        return make_snapshot(reward, finished);
    }

private:
    gamebot::StepSnapshot make_snapshot(float reward, bool terminated) const {
        gamebot::StepSnapshot s;
        s.agent_ids = {0};
        const auto obs = econ.build_obs();
        s.obs.assign(obs.begin(), obs.end());
        const auto mask = econ.action_mask();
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
    cfg.inspect_level = inspect_full ? BOT_INSPECT_LEVEL_C_FULL_DISTRIBUTION : BOT_INSPECT_LEVEL_C_SUMMARY;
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
        if (line.empty()) continue;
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

struct MatchEvalAgg {
    int match_wins = 0;
    int rounds_won = 0;
    int total_rounds = 0;
    int kills = 0;
    int headshots = 0;
    int plants_defuses = 0;
    double sum_infer_us = 0.0;
    int infer_calls = 0;
};

MatchEvalAgg evaluate_config(
    int matches,
    uint64_t base_seed,
    BotRuntimeHandle* combat_handle,
    BotRuntimeHandle* buy_handle,
    bool random_combat,
    bool random_buy,
    std::vector<std::string>* buy_contexts,
    std::vector<std::string>* combat_contexts,
    int record_combat_matches
) {
    MatchEvalAgg agg;
    cs2::CS2EconomyState econ;
    cs2::CS2Arena arena;

    for (int m = 0; m < matches; ++m) {
        const uint64_t m_seed = base_seed + static_cast<uint64_t>(m) * 101u;
        std::mt19937_64 rng(m_seed);
        const int bot_team = m % 2;
        const int opp_team = 1 - bot_team;
        econ.reset(m_seed, bot_team);

        for (int r = 1; r <= cs2::NUM_MATCH_ROUNDS; ++r) {
            int32_t buy_tier = 0;
            const auto b_obs = econ.build_obs();
            const auto b_mask = econ.action_mask();
            if (!random_buy && buy_handle != nullptr) {
                const uint64_t aid = 0;
                BotDecisionSummaryC b_sum{};
                BotStatus st = bot_runtime_step_batch(
                    buy_handle,
                    static_cast<uint64_t>(m * 10 + r),
                    &aid,
                    b_obs.data(),
                    b_obs.size(),
                    b_mask.data(),
                    b_mask.size(),
                    1,
                    &buy_tier,
                    1,
                    nullptr,
                    0,
                    &b_sum,
                    1);
                if (st != BOT_STATUS_OK || buy_tier < 0 || buy_tier >= 6 || b_mask[static_cast<size_t>(buy_tier)] != 1) {
                    buy_tier = 0;
                }
                if (buy_contexts != nullptr) {
                    econ.apply_buy(bot_team, buy_tier);
                    buy_contexts->push_back(econ.json_context());
                } else {
                    econ.apply_buy(bot_team, buy_tier);
                }
            } else {
                std::vector<int32_t> legal;
                for (int32_t k = 0; k < 6; ++k) {
                    if (b_mask[static_cast<size_t>(k)] == 1) legal.push_back(k);
                }
                std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
                buy_tier = legal[pick(rng)];
                econ.apply_buy(bot_team, buy_tier);
            }

            econ.apply_buy(opp_team, econ.choose_heuristic_buy(opp_team));

            const bool rec = (combat_contexts != nullptr && m < record_combat_matches && r <= 2);
            const auto rsum = simulate_round(
                arena,
                combat_handle,
                m_seed * 37u + static_cast<uint64_t>(r),
                r,
                bot_team,
                econ.loadout_weapons,
                econ.loadout_armors,
                econ.loadout_utils,
                rng,
                random_combat,
                rec ? combat_contexts : nullptr);

            agg.total_rounds += 1;
            if (rsum.winner_team == bot_team) agg.rounds_won += 1;
            agg.kills += (bot_team == 0) ? rsum.kills_t : rsum.kills_ct;
            agg.headshots += (bot_team == 0) ? rsum.hs_t : rsum.hs_ct;
            agg.plants_defuses += (bot_team == 0) ? rsum.plants : rsum.defuses;
            agg.sum_infer_us += rsum.sum_infer_us;
            agg.infer_calls += rsum.infer_calls;

            const int my_kills = (bot_team == 0) ? rsum.kills_t : rsum.kills_ct;
            econ.settle_round(rsum.winner_team, rsum.bomb_planted, rsum.bomb_exploded, my_kills, rsum.alive_end);
        }

        const int my_score = (bot_team == 0) ? econ.score_t : econ.score_ct;
        const int opp_score = (bot_team == 0) ? econ.score_ct : econ.score_t;
        if (my_score > opp_score) agg.match_wins += 1;
    }

    return agg;
}

int run_self_tests() {
    cs2::CS2Arena arena;
    arena.reset_round(7, {2, 2, 3, 3}, {100.0f, 100.0f, 100.0f, 100.0f}, {7u, 7u, 15u, 15u}, 1);

    // 1. Obs dims & finite check
    const auto obs0 = arena.build_obs(0);
    if (obs0.size() != cs2::COMBAT_OBS_DIM) return 1;
    for (float v : obs0) {
        if (!std::isfinite(v)) return 1;
    }

    // 2. Wall blocks LOS across TRIPLE (4.6..7.2, -1.8..1.8)
    if (arena.has_los(2.0f, 0.0f, 9.0f, 0.0f, false)) return 2;
    if (!arena.has_los(2.0f, 2.8f, 8.5f, 2.8f, false)) return 2;

    // 3. Smoke blocks LOS when check_smoke=true, ignores when check_smoke=false
    arena.smokes.push_back(cs2::SmokeCloud{5.0f, 2.8f, 2.0f, 100, 100});
    if (arena.has_los(2.0f, 2.8f, 8.5f, 2.8f, true)) return 3;
    if (!arena.has_los(2.0f, 2.8f, 8.5f, 2.8f, false)) return 3;
    arena.smokes.clear();

    // 4. Circle-AABB collision prevents entering TETRIS (-0.5..2.0, -7.2..-4.5)
    float tx = 0.5f;
    float ty = -5.8f;
    cs2::resolve_wall_collision(tx, ty, cs2::PLAYER_RADIUS);
    if (tx > -0.5f && tx < 2.0f && ty > -7.2f && ty < -4.5f) return 4;

    // 5. Fire decrements ammo, enables reload mask, 0 ammo blocks Fire
    arena.ops[0].ammo = 1;
    if (arena.action_mask(0)[1] != 1) return 5;
    std::array<int32_t, 4> discs{{1, 0, 0, 0}};
    std::array<std::array<float, 4>, 4> conts{{{{0.0f, 0.0f, 1.0f, 0.0f}}, {{0, 0, 1, 0}}, {{0, 0, -1, 0}}, {{0, 0, -1, 0}}}};
    arena.step_all(discs, conts, nullptr);
    if (arena.ops[0].ammo != 0 || arena.action_mask(0)[1] != 0 || arena.action_mask(0)[3] != 1) return 5;

    // 6. Plant C4 inside Bombsite A
    arena.reset_round(11, {2, 2, 3, 3}, {100, 100, 100, 100}, {0, 0, 0, 0}, 1);
    arena.ops[0].x = 3.0f;
    arena.ops[0].y = -2.0f;
    arena.ops[2].x = 13.0f;
    arena.ops[3].x = 13.0f;
    if (arena.action_mask(0)[7] != 1) return 6;
    for (int t = 0; t < cs2::BOMB_PLANT_TICKS; ++t) {
        arena.ops[2].x = 13.0f;
        arena.ops[2].y = 4.0f;
        arena.ops[3].x = 13.0f;
        arena.ops[3].y = -4.0f;
        arena.step_all({7, 0, 0, 0}, conts, nullptr);
    }
    if (!arena.bomb_planted) return 6;

    // 7. Defuse C4 with kit
    arena.ops[2].x = arena.bomb_x;
    arena.ops[2].y = arena.bomb_y;
    arena.ops[2].has_kit = true;
    arena.ops[0].alive = false;
    arena.ops[1].alive = false;
    if (arena.action_mask(2)[7] != 1) return 7;
    cs2::RoundStepResult def_res;
    for (int t = 0; t < cs2::DEFUSE_KIT_TICKS; ++t) {
        def_res = arena.step_all({0, 0, 7, 0}, conts, nullptr);
        if (def_res.round_over) break;
    }
    if (!arena.bomb_defused || def_res.winner_team != 1) return 7;

    // 8. Flashbang blinds nearby CT (open corridor at y = 2.8)
    arena.reset_round(19, {2, 2, 3, 3}, {100, 100, 100, 100}, {0, 0, 0, 0}, 1);
    arena.ops[2].x = 6.0f;
    arena.ops[2].y = 2.8f;
    arena.ops[2].aim_x = -1.0f;
    arena.ops[2].aim_y = 0.0f;
    arena.grenades.push_back(cs2::ActiveGrenade{1, 0, 0, 3.0f, 2.8f, 0.0f, 0.0f, 1, false});
    arena.step_all({0, 0, 0, 0}, conts, nullptr);
    if (arena.ops[2].flash_ticks <= 0) return 8;

    // 9. Economy masks unaffordable buy tiers in Pistol Round ($800)
    cs2::CS2EconomyState econ;
    econ.reset(5, 0);
    if (econ.build_obs().size() != cs2::BUY_OBS_DIM) return 9;
    const auto em = econ.action_mask();
    if (em[0] != 1 || em[1] != 0 || em[4] != 0 || em[5] != 0) return 9;

    // 10. Human OperatorOverride + NonBlockingBridgeServer Idle check
    const float x_before = arena.ops[0].x;
    cs2::OperatorOverride ovr{0, 1.0f, 0.0f, 1.0f, 0.0f, 0};
    arena.step_all({0, 0, 0, 0}, conts, &ovr);
    if (arena.ops[0].x <= x_before) return 10;

    CS2CombatBridgeEnv nb_env;
    gamebot::NonBlockingBridgeServer nb_srv;
    if (!nb_srv.start(0, "127.0.0.1", false) || nb_srv.port() == 0) return 11;
    if (nb_srv.poll_once(nb_env) != gamebot::PollStatus::Idle) return 12;
    nb_srv.stop();

    // 11. Scripted vs Scripted bots navigate unobstructed and engage within round
    arena.reset_round(23, {2, 2, 3, 3}, {100, 100, 100, 100}, {7, 7, 15, 15}, 1);
    int total_kills_script = 0;
    bool planted_script = false;
    for (int t = 0; t < cs2::MAX_ROUND_TICKS; ++t) {
        std::array<int32_t, 4> sd{};
        std::array<std::array<float, 4>, 4> sc{};
        for (int i = 0; i < 4; ++i) arena.compute_scripted_action(i, sd[static_cast<size_t>(i)], sc[static_cast<size_t>(i)]);
        const auto sres = arena.step_all(sd, sc, nullptr);
        total_kills_script += sres.kills[0] + sres.kills[1] + sres.kills[2] + sres.kills[3];
        if (arena.bomb_planted) planted_script = true;
        if (sres.round_over) break;
    }
    if (total_kills_script == 0 && !planted_script) return 13;

    std::printf("cs2_bench C++ unit tests passed (11/11 invariants)\n");
    return 0;
}

void CALLBACK telemetry_cb(const BotDecisionSummaryC* summary, void* user_data) {
    if (summary == nullptr || user_data == nullptr) return;
    if (summary->agent_id != 0) return;
    auto* tel = static_cast<cs2_gui::LiveTelemetry*>(user_data);
    tel->last_action = summary->chosen_action;
    tel->chosen_prob = summary->chosen_prob;
    tel->entropy = summary->entropy;
    tel->latency_us = summary->latency_us;
    tel->reason_code = static_cast<int>(summary->reason);
    tel->has_inference = true;
}

int run_bridge_nonblocking_mode(uint16_t port, uint32_t steps_per_frame) {
    CS2CombatBridgeEnv env;
    gamebot::NonBlockingBridgeServer server;
    if (!server.start(port, "127.0.0.1", true)) {
        std::fprintf(stderr, "NonBlockingBridgeServer failed to start\n");
        return 1;
    }
    for (;;) {
        gamebot::PollStatus st = gamebot::PollStatus::Idle;
        const uint32_t ran = server.poll_up_to(env, steps_per_frame, &st);
        if (st == gamebot::PollStatus::Closed && server.total_steps() > 0) return 0;
        if (st == gamebot::PollStatus::Error) return 1;
        if (ran == 0) Sleep(1);
    }
}

int run_bridge_visual_mode(
    uint16_t port,
    uint32_t steps_per_frame,
    int smoke_frames,
    const std::string& capture_bmp
) {
    CS2CombatBridgeEnv env;
    env.reset(101);

    gamebot::NonBlockingBridgeServer server;
    if (!server.start(port, "127.0.0.1", true)) {
        std::fprintf(stderr, "NonBlockingBridgeServer failed to start\n");
        return 1;
    }

    cs2_gui::CS2Window win;
    if (!win.create("CS2 Bench 2v2 — Treinamento PPO ao Vivo (Bridge Nao-Bloqueante)")) {
        return 1;
    }

    cs2_gui::LiveTelemetry tel;
    tel.is_training_bridge = true;
    tel.mode_badge = "TREINAMENTO PPO CS2 AO VIVO";
    tel.bridge_port = server.port();
    tel.status_line = "Bridge nao-bloqueante ativa; janela responsiva.";

    int frame = 0;
    while (win.pump_messages()) {
        auto& inp = win.input();
        if (inp.request_reset) {
            inp.request_reset = false;
            env.reset(101u + static_cast<uint64_t>(frame));
            tel.push_event("Round reiniciado manualmente");
        }
        if (inp.request_flash) {
            inp.request_flash = false;
            env.arena.throw_tactical_flash_on_site();
            tel.push_event("[F] Flashbang lancada no Site A");
        }
        if (inp.request_smoke) {
            inp.request_smoke = false;
            env.arena.drop_tactical_smoke_on_site();
            tel.push_event("[G] Smoke tatica no Site A");
        }

        win.sample_human_override(env.arena, env.active_human_override);

        if (!inp.paused) {
            const uint32_t cap = std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(steps_per_frame) * inp.speed_mult)));
            gamebot::PollStatus st = gamebot::PollStatus::Idle;
            const uint32_t stepped = server.poll_up_to(env, cap, &st);
            if (stepped > 0) {
                tel.last_action = env.last_discrete;
                tel.continuous_cmd = env.last_continuous;
                tel.last_reward = env.last_reward;
            }
        }

        tel.bridge_connected = server.is_connected();
        tel.bridge_steps = server.total_steps();
        tel.focused_agent = (env.controlled_team == 0) ? 0 : 2;
        win.render(env.arena, tel);

        ++frame;
        if (inp.request_save_bmp) {
            inp.request_save_bmp = false;
            if (!capture_bmp.empty()) win.save_bmp(capture_bmp);
        }
        if (smoke_frames > 0 && frame >= smoke_frames) {
            if (!capture_bmp.empty()) win.save_bmp(capture_bmp);
            break;
        }
        Sleep(16);
    }

    server.stop();
    return 0;
}

int run_play_mode(
    const std::string& combat_manifest,
    const std::string& buy_manifest,
    const std::string& dylib_path,
    const std::string& combat_log,
    const std::string& buy_log,
    uint64_t seed,
    bool initial_stochastic,
    float temperature,
    int smoke_frames,
    const std::string& capture_bmp
) {
    if (!combat_log.empty()) std::remove(combat_log.c_str());
    if (!buy_log.empty()) std::remove(buy_log.c_str());

    cs2_gui::LiveTelemetry tel;
    BotRuntimeHandle* combat_t_greedy = create_ffi_runtime(
        combat_manifest, dylib_path, !combat_log.empty(), combat_log, false, 1.0f, &telemetry_cb, &tel);
    BotRuntimeHandle* combat_t_stoch = create_ffi_runtime(
        combat_manifest, dylib_path, true, "", true, temperature, &telemetry_cb, &tel);
    BotRuntimeHandle* combat_ct = create_ffi_runtime(
        combat_manifest, dylib_path, false, "", false, 1.0f, nullptr, nullptr);
    BotRuntimeHandle* buy_h = create_ffi_runtime(
        buy_manifest, dylib_path, !buy_log.empty(), buy_log, false, 1.0f, nullptr, nullptr);

    cs2_gui::CS2Window win;
    if (!win.create("Counter-Strike 2 Bench 2v2 — Interativo (Humano vs IA)")) {
        bot_runtime_destroy(combat_t_greedy);
        bot_runtime_destroy(combat_t_stoch);
        bot_runtime_destroy(combat_ct);
        bot_runtime_destroy(buy_h);
        return 1;
    }
    win.input().stochastic = initial_stochastic;

    cs2::CS2EconomyState econ;
    cs2::CS2Arena arena;
    std::vector<std::string> buy_contexts;
    std::vector<std::string> combat_contexts;
    uint64_t match_idx = 0;
    uint64_t global_tick = 0;
    int buy_overlay_frames = 0;
    float sim_accum = 0.0f;

    auto start_buy_phase = [&](bool reset_match) {
        if (reset_match) {
            match_idx += 1;
            econ.reset(seed + match_idx * 101u, 0);
            arena.kill_feed.clear();
            tel.push_event("Nova partida BO6 iniciada!");
        }
        auto run_buy_for_team = [&](int team, bool log_buy) -> int {
            econ.controlled_team = team;
            const auto b_obs = econ.build_obs();
            const auto b_mask = econ.action_mask();
            const uint64_t aid = 0;
            int32_t tier = 0;
            BotDecisionSummaryC b_sum{};
            if (log_buy) {
                BotStatus st = bot_runtime_step_batch(
                    buy_h,
                    static_cast<uint64_t>(match_idx * 16u + static_cast<uint64_t>(econ.round)),
                    &aid,
                    b_obs.data(),
                    b_obs.size(),
                    b_mask.data(),
                    b_mask.size(),
                    1,
                    &tier,
                    1,
                    nullptr,
                    0,
                    &b_sum,
                    1);
                if (st != BOT_STATUS_OK || tier < 0 || tier >= 6 || b_mask[static_cast<size_t>(tier)] != 1) {
                    tier = 0;
                }
                econ.apply_buy(team, tier);
                if (!buy_log.empty()) {
                    buy_contexts.push_back(econ.json_context());
                }
            } else {
                tier = econ.choose_heuristic_buy(team);
                econ.apply_buy(team, tier);
            }
            return tier;
        };

        const int t_pick = run_buy_for_team(0, true);
        const int ct_pick = run_buy_for_team(1, false);
        econ.controlled_team = 0;

        tel.round = econ.round;
        tel.score_t = econ.score_t;
        tel.score_ct = econ.score_ct;
        tel.money_t = econ.money_t;
        tel.money_ct = econ.money_ct;
        tel.buy_chosen_t = t_pick;
        tel.buy_chosen_ct = ct_pick;
        tel.buy_screen_title = "BUY MENU — ROUND " + std::to_string(econ.round) + "/6";
        tel.buy_overlay_active = true;
        buy_overlay_frames = 18;

        const uint64_t r_seed = (seed + match_idx * 101u) * 37u + static_cast<uint64_t>(econ.round);
        arena.reset_round(r_seed, econ.loadout_weapons, econ.loadout_armors, econ.loadout_utils, econ.round);
        tel.push_event(
            std::string("R") + std::to_string(econ.round) + " Buy: T=" +
            cs2::buy_tiers()[static_cast<size_t>(t_pick)].name);
    };

    start_buy_phase(true);

    static const char* kActLabels[8] = {
        "hold_or_move", "fire", "walk_steady", "reload", "throw_smoke", "throw_flash", "throw_he", "plant_or_defuse"};

    int frame = 0;
    while (win.pump_messages()) {
        auto& inp = win.input();
        if (inp.request_toggle_stochastic) {
            inp.request_toggle_stochastic = false;
            inp.stochastic = !inp.stochastic;
            tel.push_event(inp.stochastic ? "[T] Politica: Estocastica" : "[T] Politica: Greedy");
        }
        if (inp.request_reset) {
            inp.request_reset = false;
            start_buy_phase(true);
        }
        if (inp.request_flash) {
            inp.request_flash = false;
            if (arena.throw_tactical_flash_on_site()) {
                tel.push_event("[F] Flashbang de treino lancada no Site A");
            }
        }
        if (inp.request_smoke) {
            inp.request_smoke = false;
            if (arena.drop_tactical_smoke_on_site()) {
                tel.push_event("[G] Smoke tatica criada no Site A");
            }
        }

        if (!inp.paused) {
            if (buy_overlay_frames > 0) {
                buy_overlay_frames -= 1;
                if (buy_overlay_frames == 0) {
                    tel.buy_overlay_active = false;
                    tel.status_line = "Round em andamento: execute no Bombsite A ou tente o retake!";
                }
            } else {
                sim_accum += 0.34f * inp.speed_mult;
                int sub = 0;
                while (sim_accum >= 1.0f && sub < 5) {
                    sim_accum -= 1.0f;
                    ++sub;

                    cs2::OperatorOverride human_ovr;
                    win.sample_human_override(arena, human_ovr);

                    auto infer_team = [&](BotRuntimeHandle* handle, int base, std::array<int32_t, 4>& d_all, std::array<std::array<float, 4>, 4>& c_all, bool log_t) {
                        const uint64_t aids[2] = {0, 1};
                        std::array<float, cs2::COMBAT_OBS_DIM * 2> b_obs{};
                        std::array<uint8_t, 16> b_mask{};
                        for (int s = 0; s < 2; ++s) {
                            const auto ob = arena.build_obs(base + s);
                            const auto mk = arena.action_mask(base + s);
                            std::copy(ob.begin(), ob.end(), b_obs.begin() + s * static_cast<int>(cs2::COMBAT_OBS_DIM));
                            std::copy(mk.begin(), mk.end(), b_mask.begin() + s * 8);
                        }
                        int32_t out_d[2] = {0, 0};
                        float out_c[8] = {0};
                        BotDecisionSummaryC sums[2]{};
                        BotStatus st = bot_runtime_step_batch(
                            handle,
                            global_tick,
                            aids,
                            b_obs.data(),
                            b_obs.size(),
                            b_mask.data(),
                            b_mask.size(),
                            2,
                            out_d,
                            2,
                            out_c,
                            8,
                            sums,
                            2);
                        if (st == BOT_STATUS_OK) {
                            for (int s = 0; s < 2; ++s) {
                                const size_t ai = static_cast<size_t>(base + s);
                                int32_t act = out_d[s];
                                if (act < 0 || act >= 8 || b_mask[static_cast<size_t>(s * 8 + act)] != 1) act = 0;
                                d_all[ai] = act;
                                for (int k = 0; k < 4; ++k) c_all[ai][static_cast<size_t>(k)] = out_c[s * 4 + k];
                            }
                            if (log_t) {
                                std::copy(b_mask.begin(), b_mask.begin() + 8, tel.last_mask.begin());
                                for (int k = 0; k < 4; ++k) tel.continuous_cmd[static_cast<size_t>(k)] = c_all[0][static_cast<size_t>(k)];
                                if (!combat_log.empty()) {
                                    combat_contexts.push_back(combat_json_context(arena, 0, kActLabels[d_all[0]]));
                                }
                            }
                        }
                    };

                    std::array<int32_t, 4> d_all{};
                    std::array<std::array<float, 4>, 4> c_all{};
                    infer_team(inp.stochastic ? combat_t_stoch : combat_t_greedy, 0, d_all, c_all, true);
                    infer_team(combat_ct, 2, d_all, c_all, false);

                    tel.focused_agent = (human_ovr.agent_idx >= 0) ? human_ovr.agent_idx : 0;

                    const auto step_res = arena.step_all(
                        d_all,
                        c_all,
                        (human_ovr.agent_idx >= 0) ? &human_ovr : nullptr);
                    global_tick += 1;

                    if (step_res.round_over) {
                        std::array<bool, 4> alive_end{
                            arena.ops[0].alive, arena.ops[1].alive, arena.ops[2].alive, arena.ops[3].alive};
                        const int t_kills = step_res.kills[0] + step_res.kills[1];
                        econ.settle_round(step_res.winner_team, arena.bomb_planted, arena.bomb_exploded, t_kills, alive_end);
                        tel.score_t = econ.score_t;
                        tel.score_ct = econ.score_ct;
                        tel.money_t = econ.money_t;
                        tel.money_ct = econ.money_ct;
                        tel.push_event(step_res.winner_team == 0 ? "Round vencido pelos Ts!" : "Round vencido pelos CTs!");

                        if (econ.round > cs2::NUM_MATCH_ROUNDS) {
                            start_buy_phase(true);
                        } else {
                            start_buy_phase(false);
                        }
                        break;
                    }
                }
            }
        }

        win.render(arena, tel);
        ++frame;
        if (inp.request_save_bmp) {
            inp.request_save_bmp = false;
            if (!capture_bmp.empty()) win.save_bmp(capture_bmp);
        }
        if (smoke_frames > 0 && frame >= smoke_frames) {
            if (!capture_bmp.empty()) win.save_bmp(capture_bmp);
            break;
        }
        Sleep(16);
    }

    bot_runtime_destroy(combat_t_greedy);
    bot_runtime_destroy(combat_t_stoch);
    bot_runtime_destroy(combat_ct);
    bot_runtime_destroy(buy_h);

    enrich_jsonl_with_contexts(combat_log, combat_contexts);
    enrich_jsonl_with_contexts(buy_log, buy_contexts);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode;
    std::string combat_manifest;
    std::string buy_manifest;
    std::string dylib_path;
    std::string combat_log;
    std::string buy_log;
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
        else if (flag == "--buy-manifest") buy_manifest = next_arg();
        else if (flag == "--dylib") dylib_path = next_arg();
        else if (flag == "--combat-log") combat_log = next_arg();
        else if (flag == "--buy-log") buy_log = next_arg();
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

    if (mode == "test") return run_self_tests();
    if (mode == "bridge-combat") {
        CS2CombatBridgeEnv env;
        return gamebot::BridgeServer::serve_stdio_ready(env);
    }
    if (mode == "bridge-selfplay") {
        CS2SelfPlayBridgeEnv env;
        return gamebot::BridgeServer::serve_stdio_ready(env);
    }
    if (mode == "bridge-buy") {
        if (combat_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest required for bridge-buy\n");
            return 2;
        }
        BotRuntimeHandle* combat_h = create_ffi_runtime(combat_manifest, dylib_path, false, "");
        CS2BuyBridgeEnv env(combat_h);
        int rc = gamebot::BridgeServer::serve_stdio_ready(env);
        bot_runtime_destroy(combat_h);
        return rc;
    }
    if (mode == "bridge-nonblocking") {
        return run_bridge_nonblocking_mode(port, steps_per_frame);
    }
    if (mode == "bridge-visual") {
        return run_bridge_visual_mode(port, steps_per_frame, smoke_frames, capture_bmp);
    }
    if (mode == "play") {
        if (combat_manifest.empty() || buy_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest and --buy-manifest required for play\n");
            return 2;
        }
        return run_play_mode(
            combat_manifest,
            buy_manifest,
            dylib_path,
            combat_log,
            buy_log,
            seed,
            stochastic,
            temperature,
            smoke_frames,
            capture_bmp);
    }
    if (mode == "eval") {
        if (combat_manifest.empty() || buy_manifest.empty()) {
            std::fprintf(stderr, "--combat-manifest and --buy-manifest required for eval\n");
            return 2;
        }
        if (!combat_log.empty()) std::remove(combat_log.c_str());
        if (!buy_log.empty()) std::remove(buy_log.c_str());

        BotRuntimeHandle* combat_h = create_ffi_runtime(combat_manifest, dylib_path, !combat_log.empty(), combat_log);
        BotRuntimeHandle* combat_eval = create_ffi_runtime(combat_manifest, dylib_path, false, "");
        BotRuntimeHandle* buy_h = create_ffi_runtime(buy_manifest, dylib_path, !buy_log.empty(), buy_log);

        std::vector<std::string> buy_contexts;
        std::vector<std::string> combat_contexts;
        const int logged_m = std::min(3, episodes);
        MatchEvalAgg full_log = evaluate_config(logged_m, seed, combat_h, buy_h, false, false, &buy_contexts, &combat_contexts, logged_m);
        MatchEvalAgg full_rest = evaluate_config(
            episodes - logged_m, seed + static_cast<uint64_t>(logged_m) * 101u, combat_eval, buy_h, false, false, &buy_contexts, nullptr, 0);
        MatchEvalAgg full{
            full_log.match_wins + full_rest.match_wins,
            full_log.rounds_won + full_rest.rounds_won,
            full_log.total_rounds + full_rest.total_rounds,
            full_log.kills + full_rest.kills,
            full_log.headshots + full_rest.headshots,
            full_log.plants_defuses + full_rest.plants_defuses,
            full_log.sum_infer_us + full_rest.sum_infer_us,
            full_log.infer_calls + full_rest.infer_calls};

        MatchEvalAgg ablation = evaluate_config(episodes, seed, combat_eval, nullptr, false, true, nullptr, nullptr, 0);
        MatchEvalAgg baseline = evaluate_config(episodes, seed, nullptr, nullptr, true, true, nullptr, nullptr, 0);

        bot_runtime_destroy(combat_h);
        bot_runtime_destroy(combat_eval);
        bot_runtime_destroy(buy_h);

        enrich_jsonl_with_contexts(buy_log, buy_contexts);
        enrich_jsonl_with_contexts(combat_log, combat_contexts);

        auto print_row = [episodes](const char* name, const MatchEvalAgg& a) {
            const double ep = static_cast<double>(episodes);
            const double m_pct = 100.0 * static_cast<double>(a.match_wins) / ep;
            const double r_pct = 100.0 * static_cast<double>(a.rounds_won) / std::max(1, a.total_rounds);
            const double kpg = static_cast<double>(a.kills) / ep;
            const double hsp = 100.0 * static_cast<double>(a.headshots) / std::max(1, a.kills);
            const double avg_us = (a.infer_calls > 0) ? (a.sum_infer_us / static_cast<double>(a.infer_calls)) : 0.0;
            std::printf(
                "| %-34s | %5.1f%% | %5.1f%% | %5.1f | %5.1f%% | %5d | %8.1f |\n",
                name, m_pct, r_pct, kpg, hsp, a.plants_defuses, avg_us);
        };

        std::printf("\n=== Counter-Strike 2 Bench Evaluation (%d matches x 6 rounds) ===\n", episodes);
        std::printf("| Configuration                      | MatchW | RoundW | Kills | HS Pct | Obj   | Infer us |\n");
        std::printf("|------------------------------------|--------|--------|-------|--------|-------|----------|\n");
        print_row("Full SDK (cs2_combat + cs2_buy)", full);
        print_row("Ablation (cs2_combat + RndBuy)", ablation);
        print_row("Baseline (RndCombat + RndBuy)", baseline);

        const bool beats_baseline = full.rounds_won > baseline.rounds_won && full.kills > baseline.kills;
        return beats_baseline ? 0 : 1;
    }

    std::fprintf(
        stderr,
        "usage: cs2_bench --mode <test|bridge-combat|bridge-selfplay|bridge-buy|bridge-nonblocking|bridge-visual|play|eval>\n");
    return 2;
}
