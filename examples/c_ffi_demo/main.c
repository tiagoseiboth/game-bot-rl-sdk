#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "gamebot.h"

static void on_decision(const BotDecisionSummaryC* summary, void* user_data) {
    int* count_ptr = (int*)user_data;
    if (count_ptr) {
        (*count_ptr)++;
    }
    if (summary) {
        printf("[CB] tick=%llu agent=%llu action=%d prob=%.4f entropy=%.4f reason=%d backend=%d latency_us=%u\n",
               (unsigned long long)summary->tick,
               (unsigned long long)summary->agent_id,
               summary->chosen_action,
               summary->chosen_prob,
               summary->entropy,
               (int)summary->reason,
               (int)summary->backend_used,
               summary->latency_us);
    }
}

int main(int argc, char** argv) {
    const char* manifest_path = (argc > 1) ? argv[1] : "e:\\IA\\target\\test_fixtures\\ort\\discrete\\bot_manifest.json";
    const char* dylib_path = (argc > 2) ? argv[2] : NULL;

    BotRuntimeConfigC cfg = bot_runtime_default_config();
    cfg.enable_directml = true;
    cfg.gpu_batch_threshold = 2;
    cfg.inspect_level = BOT_INSPECT_LEVEL_C_FULL_DISTRIBUTION;
    cfg.ort_dylib_path = dylib_path;

    int callback_hits = 0;
    BotRuntimeHandle* handle = NULL;
    BotStatus st = bot_runtime_create(manifest_path, &cfg, on_decision, &callback_hits, &handle);
    if (st != BOT_STATUS_OK || handle == NULL) {
        char err[256] = {0};
        bot_runtime_last_error(err, sizeof(err));
        fprintf(stderr, "bot_runtime_create failed (%d): %s\n", (int)st, err);
        return 1;
    }

    uintptr_t obs_dim = bot_runtime_obs_dim(handle);
    uintptr_t mask_size = bot_runtime_action_mask_size(handle);
    printf("Loaded runtime: obs_dim=%zu mask_size=%zu\n", obs_dim, mask_size);

    const uint64_t agent_ids[4] = {101, 102, 103, 104};
    const float obs[16] = {
        1.0f, 0.2f, -0.5f, 0.3f,
        -0.8f, 0.6f, 0.4f, -0.2f,
        1.0f, 0.2f, -0.5f, 0.3f,
        -0.8f, 0.6f, 0.4f, -0.2f
    };
    const uint8_t masks[12] = {
        1, 1, 1,
        1, 1, 1,
        1, 0, 0,
        1, 1, 1
    };
    int32_t out_discrete[4] = {-1, -1, -1, -1};
    BotDecisionSummaryC summaries[4];

    st = bot_runtime_step_batch(
        handle,
        0,
        agent_ids,
        obs,
        16,
        masks,
        12,
        4,
        out_discrete,
        4,
        NULL,
        0,
        summaries,
        4
    );
    if (st != BOT_STATUS_OK) {
        char err[256] = {0};
        bot_runtime_last_error(err, sizeof(err));
        fprintf(stderr, "bot_runtime_step_batch failed (%d): %s\n", (int)st, err);
        bot_runtime_destroy(handle);
        return 2;
    }

    if (callback_hits != 4 || out_discrete[2] != 0) {
        fprintf(stderr, "unexpected C FFI outputs: hits=%d action2=%d\n", callback_hits, out_discrete[2]);
        bot_runtime_destroy(handle);
        return 3;
    }

    printf("C FFI Demo OK: callbacks=%d, masked agent 103 action=%d\n", callback_hits, out_discrete[2]);
    bot_runtime_destroy(handle);
    return 0;
}
