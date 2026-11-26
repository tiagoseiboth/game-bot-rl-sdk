use std::collections::HashMap;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::InferenceBackend;
use crate::error::CoreError;
use crate::inspector::{
    BackendKind, DecisionCallback, DecisionInspector, DecisionReason, DecisionRecord,
    DiscreteBranchRecord, FallbackCause, InspectorConfig, PolicyMode,
};
use crate::policy::{sample_continuous, select_discrete_branch};
use crate::spec::BotSpec;

/// Action emitted for a single agent on a tick.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentAction {
    pub discrete: Vec<i32>,
    pub continuous: Vec<f32>,
    pub reason: DecisionReason,
}

/// Runtime configuration for [`BotRuntime`].
#[derive(Debug, Clone)]
pub struct BotRuntimeConfig {
    pub policy_mode: PolicyMode,
    pub seed: u64,
    pub decision_interval_ticks: u32,
    pub inspector_config: InspectorConfig,
}

impl Default for BotRuntimeConfig {
    fn default() -> Self {
        Self {
            policy_mode: PolicyMode::Greedy,
            seed: 0,
            decision_interval_ticks: 1,
            inspector_config: InspectorConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct CachedDecision {
    tick: u64,
    discrete: Vec<i32>,
    continuous: Vec<f32>,
}

/// Multi-agent batched policy runtime with action masking, tick caching, safe fallback, and probability inspection.
pub struct BotRuntime {
    spec: BotSpec,
    backend: Box<dyn InferenceBackend>,
    config: BotRuntimeConfig,
    rng: ChaCha8Rng,
    cache: HashMap<u64, CachedDecision>,
    inspector: DecisionInspector,
}

impl BotRuntime {
    pub fn new(
        spec: BotSpec,
        backend: Box<dyn InferenceBackend>,
        config: BotRuntimeConfig,
        callback: Option<DecisionCallback>,
    ) -> Result<Self, CoreError> {
        spec.validate()?;
        let inspector = DecisionInspector::new(config.inspector_config.clone(), callback)?;
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        Ok(Self {
            spec,
            backend,
            config,
            rng,
            cache: HashMap::new(),
            inspector,
        })
    }

    pub fn spec(&self) -> &BotSpec {
        &self.spec
    }

    pub fn inspector(&self) -> &DecisionInspector {
        &self.inspector
    }

    pub fn inspector_mut(&mut self) -> &mut DecisionInspector {
        &mut self.inspector
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    fn safe_action(&self, cause: FallbackCause) -> AgentAction {
        AgentAction {
            discrete: self.spec.default_safe_action.discrete.clone(),
            continuous: self.spec.default_safe_action.continuous.clone(),
            reason: DecisionReason::Fallback(cause),
        }
    }

    fn cached_action_is_legal(&self, cached: &CachedDecision, agent_mask: Option<&[u8]>) -> bool {
        let Some(mask) = agent_mask else {
            return true;
        };
        let mut offset = 0usize;
        for (&branch_size, &chosen) in self
            .spec
            .action_spec
            .discrete_branches()
            .iter()
            .zip(cached.discrete.iter())
        {
            if chosen < 0 || (chosen as usize) >= branch_size {
                return false;
            }
            if mask[offset + chosen as usize] == 0 {
                return false;
            }
            offset += branch_size;
        }
        true
    }

    fn record_simple(
        &mut self,
        tick: u64,
        agent_id: u64,
        backend_used: BackendKind,
        latency_us: u32,
        reason: DecisionReason,
    ) {
        if self.inspector.is_enabled_for(tick, agent_id) {
            self.inspector.record(DecisionRecord {
                tick,
                agent_id,
                backend_used,
                latency_us,
                policy_mode: self.config.policy_mode,
                reason,
                discrete_branches: Vec::new(),
                continuous: None,
            });
        }
    }

    /// Evaluates or reuses actions for `agent_ids.len()` bots in one batched backend pass.
    pub fn step_batch(
        &mut self,
        tick: u64,
        agent_ids: &[u64],
        obs_flat: &[f32],
        masks_flat: Option<&[u8]>,
        out_actions: &mut Vec<AgentAction>,
    ) -> Result<(), CoreError> {
        let n_agents = agent_ids.len();
        let expected_obs = n_agents * self.spec.obs_dim;
        if obs_flat.len() != expected_obs {
            return Err(CoreError::DimensionMismatch {
                expected: expected_obs,
                actual: obs_flat.len(),
            });
        }

        let mask_size = self.spec.action_mask_size();
        if let Some(masks) = masks_flat {
            let expected_masks = n_agents * mask_size;
            if masks.len() != expected_masks {
                return Err(CoreError::DimensionMismatch {
                    expected: expected_masks,
                    actual: masks.len(),
                });
            }
        }

        out_actions.clear();
        if n_agents == 0 {
            return Ok(());
        }
        out_actions.resize(n_agents, self.safe_action(FallbackCause::BackendError));

        let interval = self.config.decision_interval_ticks.max(1) as u64;
        let obs_dim = self.spec.obs_dim;

        let mut infer_indices = Vec::with_capacity(n_agents);
        let mut clean_obs = Vec::with_capacity(n_agents * obs_dim);

        for (i, &agent_id) in agent_ids.iter().enumerate() {
            let agent_obs = &obs_flat[i * obs_dim..(i + 1) * obs_dim];
            let agent_mask =
                masks_flat.map(|m| &m[i * mask_size..(i + 1) * mask_size]);

            if interval > 1 {
                if let Some(cached) = self.cache.get(&agent_id) {
                    if tick >= cached.tick
                        && (tick - cached.tick) < interval
                        && self.cached_action_is_legal(cached, agent_mask)
                    {
                        out_actions[i] = AgentAction {
                            discrete: cached.discrete.clone(),
                            continuous: cached.continuous.clone(),
                            reason: DecisionReason::ReusedBetweenDecisionTicks,
                        };
                        self.record_simple(
                            tick,
                            agent_id,
                            BackendKind::Cpu,
                            0,
                            DecisionReason::ReusedBetweenDecisionTicks,
                        );
                        continue;
                    }
                }
            }

            if agent_obs.iter().any(|v| !v.is_finite()) {
                out_actions[i] = self.safe_action(FallbackCause::InvalidFloat);
                self.record_simple(
                    tick,
                    agent_id,
                    BackendKind::Cpu,
                    0,
                    DecisionReason::Fallback(FallbackCause::InvalidFloat),
                );
                continue;
            }

            infer_indices.push(i);
            clean_obs.extend_from_slice(agent_obs);
        }

        if infer_indices.is_empty() {
            return Ok(());
        }

        let infer_batch_size = infer_indices.len();
        let t0 = Instant::now();
        let backend_res = self.backend.infer_batch(&clean_obs, infer_batch_size);
        let total_latency_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
        let per_agent_latency_us = (total_latency_us / infer_batch_size as u32).max(1);

        let raw = match backend_res {
            Ok(raw) => raw,
            Err(_) => {
                for &i in &infer_indices {
                    out_actions[i] = self.safe_action(FallbackCause::BackendError);
                    self.record_simple(
                        tick,
                        agent_ids[i],
                        BackendKind::Cpu,
                        per_agent_latency_us,
                        DecisionReason::Fallback(FallbackCause::BackendError),
                    );
                }
                return Ok(());
            }
        };

        let total_logits = self.spec.total_discrete_logits();
        let cont_dim = self.spec.continuous_dim();
        if raw.logits.len() != infer_batch_size * total_logits
            || raw.mean.len() != infer_batch_size * cont_dim
            || raw.log_std.len() != infer_batch_size * cont_dim
        {
            for &i in &infer_indices {
                out_actions[i] = self.safe_action(FallbackCause::DimensionMismatch);
                self.record_simple(
                    tick,
                    agent_ids[i],
                    raw.backend_used,
                    per_agent_latency_us,
                    DecisionReason::Fallback(FallbackCause::DimensionMismatch),
                );
            }
            return Ok(());
        }

        let top_k = self.inspector.top_k();
        let mode = self.config.policy_mode;
        let branches: Vec<usize> = self.spec.action_spec.discrete_branches().to_vec();

        for (q, &orig_idx) in infer_indices.iter().enumerate() {
            let agent_id = agent_ids[orig_idx];
            let inspect_level = if self.inspector.is_enabled_for(tick, agent_id) {
                self.inspector.level()
            } else {
                crate::inspector::InspectLevel::Off
            };

            let agent_mask =
                masks_flat.map(|m| &m[orig_idx * mask_size..(orig_idx + 1) * mask_size]);
            let agent_logits = &raw.logits[q * total_logits..(q + 1) * total_logits];

            let mut discrete_actions = Vec::with_capacity(branches.len());
            let mut branch_records: Vec<DiscreteBranchRecord> =
                Vec::with_capacity(if inspect_level == crate::inspector::InspectLevel::Off {
                    0
                } else {
                    branches.len()
                });
            let mut overall_reason: Option<DecisionReason> = None;

            let mut offset = 0usize;
            for (b_idx, &b_size) in branches.iter().enumerate() {
                let b_logits = &agent_logits[offset..offset + b_size];
                let b_mask = agent_mask.map(|m| &m[offset..offset + b_size]);
                let (act, reason, rec) = select_discrete_branch(
                    &self.spec,
                    b_idx,
                    b_logits,
                    b_mask,
                    mode,
                    &mut self.rng,
                    inspect_level,
                    top_k,
                );
                discrete_actions.push(act);
                if let Some(r) = rec {
                    branch_records.push(r);
                }
                overall_reason = match (overall_reason, reason) {
                    (Some(fb @ DecisionReason::Fallback(_)), _) => Some(fb),
                    (_, fb @ DecisionReason::Fallback(_)) => Some(fb),
                    (None, r) => Some(r),
                    (Some(prev), _) => Some(prev),
                };
                offset += b_size;
            }

            let mut continuous_actions = Vec::new();
            let mut cont_record = None;
            if cont_dim > 0 {
                let agent_mean = &raw.mean[q * cont_dim..(q + 1) * cont_dim];
                let agent_log_std = &raw.log_std[q * cont_dim..(q + 1) * cont_dim];
                let (c_act, c_reason, c_rec) = sample_continuous(
                    &self.spec,
                    agent_mean,
                    agent_log_std,
                    mode,
                    &mut self.rng,
                    inspect_level,
                );
                continuous_actions = c_act;
                cont_record = c_rec;
                overall_reason = match (overall_reason, c_reason) {
                    (Some(fb @ DecisionReason::Fallback(_)), _) => Some(fb),
                    (_, fb @ DecisionReason::Fallback(_)) => Some(fb),
                    (None, r) => Some(r),
                    (Some(prev), _) => Some(prev),
                };
            }

            let final_reason = overall_reason.unwrap_or(DecisionReason::GreedyMaxProb);
            if !matches!(final_reason, DecisionReason::Fallback(_)) {
                self.cache.insert(
                    agent_id,
                    CachedDecision {
                        tick,
                        discrete: discrete_actions.clone(),
                        continuous: continuous_actions.clone(),
                    },
                );
            }

            out_actions[orig_idx] = AgentAction {
                discrete: discrete_actions,
                continuous: continuous_actions,
                reason: final_reason,
            };

            if inspect_level != crate::inspector::InspectLevel::Off {
                self.inspector.record(DecisionRecord {
                    tick,
                    agent_id,
                    backend_used: raw.backend_used,
                    latency_us: per_agent_latency_us,
                    policy_mode: mode,
                    reason: final_reason,
                    discrete_branches: branch_records,
                    continuous: cont_record,
                });
            }
        }

        Ok(())
    }
}
