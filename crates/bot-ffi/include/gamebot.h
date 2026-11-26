#ifndef GAMEBOT_FFI_H
#define GAMEBOT_FFI_H

#pragma once

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * Inference backend used for a decision.
 */
typedef enum BotBackendKindC {
  BOT_BACKEND_KIND_C_CPU = 0,
  BOT_BACKEND_KIND_C_DIRECT_ML = 1,
  BOT_BACKEND_KIND_C_STUB = 2,
} BotBackendKindC;

/**
 * Reason explaining how a discrete/continuous action was produced.
 */
typedef enum BotDecisionReasonC {
  BOT_DECISION_REASON_C_GREEDY_MAX_PROB = 0,
  BOT_DECISION_REASON_C_SAMPLED_BY_PROBABILITY = 1,
  BOT_DECISION_REASON_C_REUSED_BETWEEN_DECISION_TICKS = 2,
  BOT_DECISION_REASON_C_FALLBACK_INVALID_FLOAT = 3,
  BOT_DECISION_REASON_C_FALLBACK_ALL_ACTIONS_MASKED = 4,
  BOT_DECISION_REASON_C_FALLBACK_BACKEND_ERROR = 5,
  BOT_DECISION_REASON_C_FALLBACK_DIMENSION_MISMATCH = 6,
} BotDecisionReasonC;

/**
 * Detail level for probability-based decision logging.
 */
typedef enum BotInspectLevelC {
  BOT_INSPECT_LEVEL_C_OFF = 0,
  BOT_INSPECT_LEVEL_C_SUMMARY = 1,
  BOT_INSPECT_LEVEL_C_FULL_DISTRIBUTION = 2,
} BotInspectLevelC;

/**
 * Status codes returned by all `bot-ffi` C-ABI functions.
 */
typedef enum BotStatus {
  BOT_STATUS_OK = 0,
  BOT_STATUS_NULL_POINTER = 1,
  BOT_STATUS_INVALID_UTF8 = 2,
  BOT_STATUS_INVALID_CONFIG = 3,
  BOT_STATUS_INVALID_MANIFEST = 4,
  BOT_STATUS_CHECKSUM_MISMATCH = 5,
  BOT_STATUS_DIMENSION_MISMATCH = 6,
  BOT_STATUS_RUNTIME_ERROR = 7,
  BOT_STATUS_PANIC_CAUGHT = 255,
} BotStatus;

/**
 * Opaque runtime handle owned by the C/C++ caller and freed with [`bot_runtime_destroy`].
 */
typedef struct BotRuntimeHandle BotRuntimeHandle;

/**
 * C-ABI configuration passed to [`bot_runtime_create`].
 */
typedef struct BotRuntimeConfigC {
  bool enable_directml;
  uint32_t gpu_batch_threshold;
  int32_t directml_device_id;
  uint32_t decision_interval_ticks;
  bool stochastic;
  float temperature;
  uint64_t seed;
  enum BotInspectLevelC inspect_level;
  uint32_t top_k;
  const char *jsonl_log_path;
  const char *ort_dylib_path;
} BotRuntimeConfigC;

/**
 * Per-agent decision summary including action probability and Shannon entropy.
 */
typedef struct BotDecisionSummaryC {
  uint64_t agent_id;
  uint64_t tick;
  int32_t chosen_action;
  float chosen_prob;
  float entropy;
  enum BotDecisionReasonC reason;
  enum BotBackendKindC backend_used;
  uint32_t latency_us;
} BotDecisionSummaryC;

/**
 * Optional C callback invoked for each inspected decision record.
 */
typedef void (*BotDecisionCallbackC)(const struct BotDecisionSummaryC*, void*);

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Returns a sensible default [`BotRuntimeConfigC`] for C/C++ callers.
 */
struct BotRuntimeConfigC bot_runtime_default_config(void);

/**
 * Creates a [`BotRuntimeHandle`] from a `bot_manifest.json` path and config.
 *
 * # Safety
 * - `manifest_path` and `out_handle` must be valid, non-null pointers.
 * - `config` may be null to use defaults; if non-null, any string pointers inside must be valid nul-terminated UTF-8.
 * - `user_data` must remain valid for any callback invocations until `bot_runtime_destroy` completes.
 */
enum BotStatus bot_runtime_create(const char *manifest_path,
                                  const struct BotRuntimeConfigC *config,
                                  BotDecisionCallbackC callback,
                                  void *user_data,
                                  struct BotRuntimeHandle **out_handle);

/**
 * Returns the observation vector length required per agent, or `0` if `handle` is null.
 *
 * # Safety
 * `handle` must be null or a valid pointer created by [`bot_runtime_create`].
 */
uintptr_t bot_runtime_obs_dim(const struct BotRuntimeHandle *handle);

/**
 * Returns the number of discrete branches per agent, or `0` if `handle` is null.
 *
 * # Safety
 * `handle` must be null or a valid pointer created by [`bot_runtime_create`].
 */
uintptr_t bot_runtime_discrete_branches(const struct BotRuntimeHandle *handle);

/**
 * Returns the action mask length required per agent, or `0` if `handle` is null.
 *
 * # Safety
 * `handle` must be null or a valid pointer created by [`bot_runtime_create`].
 */
uintptr_t bot_runtime_action_mask_size(const struct BotRuntimeHandle *handle);

/**
 * Returns the continuous action length per agent, or `0` if `handle` is null.
 *
 * # Safety
 * `handle` must be null or a valid pointer created by [`bot_runtime_create`].
 */
uintptr_t bot_runtime_continuous_dim(const struct BotRuntimeHandle *handle);

/**
 * Executes one batched inference + masking + probability inspection step for `batch_size` agents.
 *
 * # Safety
 * - `handle` must be a valid pointer from [`bot_runtime_create`].
 * - When `batch_size > 0`, `agent_ids`, `obs_ptr`, and required output buffers (`out_discrete`, `out_continuous`)
 *   must be non-null and point to at least the declared element counts.
 * - `mask_ptr` and `out_summaries` may be null when unused.
 */
enum BotStatus bot_runtime_step_batch(struct BotRuntimeHandle *handle,
                                      uint64_t tick,
                                      const uint64_t *agent_ids,
                                      const float *obs_ptr,
                                      uintptr_t obs_len,
                                      const uint8_t *mask_ptr,
                                      uintptr_t mask_len,
                                      uintptr_t batch_size,
                                      int32_t *out_discrete,
                                      uintptr_t out_discrete_len,
                                      float *out_continuous,
                                      uintptr_t out_continuous_len,
                                      struct BotDecisionSummaryC *out_summaries,
                                      uintptr_t out_summaries_len);

/**
 * Copies the thread-local last error message into `out_buf` (nul-terminated) and returns full byte length.
 *
 * # Safety
 * If `buf_len > 0`, `out_buf` must point to at least `buf_len` writable bytes.
 */
uintptr_t bot_runtime_last_error(char *out_buf,
                                 uintptr_t buf_len);

/**
 * Destroys a [`BotRuntimeHandle`] allocated by [`bot_runtime_create`]. Passing null is a safe no-op.
 *
 * # Safety
 * `handle` must be null or a valid pointer previously returned by [`bot_runtime_create`] and not yet freed.
 */
void bot_runtime_destroy(struct BotRuntimeHandle *handle);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* GAMEBOT_FFI_H */
