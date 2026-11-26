use std::f32::consts::TAU;

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::inspector::{
    ActionProbEntry, ContinuousDecisionRecord, DecisionReason, DiscreteBranchRecord,
    FallbackCause, InspectLevel, PolicyMode,
};
use crate::spec::BotSpec;

/// Computes numerically stable softmax over `logits`, zeroing entries where `mask[i] == 0`.
pub fn masked_softmax(
    logits: &[f32],
    mask: Option<&[u8]>,
    temperature: f32,
) -> Result<Vec<f32>, FallbackCause> {
    if logits.is_empty() {
        return Err(FallbackCause::DimensionMismatch);
    }
    if let Some(m) = mask {
        if m.len() != logits.len() {
            return Err(FallbackCause::DimensionMismatch);
        }
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(FallbackCause::InvalidFloat);
    }

    let mut max_valid = f32::NEG_INFINITY;
    let mut has_valid = false;

    for (idx, &logit) in logits.iter().enumerate() {
        let allowed = mask.map_or(true, |m| m[idx] != 0);
        if allowed {
            if !logit.is_finite() {
                return Err(FallbackCause::InvalidFloat);
            }
            let scaled = logit / temperature;
            if !scaled.is_finite() {
                return Err(FallbackCause::InvalidFloat);
            }
            if !has_valid || scaled > max_valid {
                max_valid = scaled;
                has_valid = true;
            }
        }
    }

    if !has_valid {
        return Err(FallbackCause::AllActionsMasked);
    }

    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (idx, &logit) in logits.iter().enumerate() {
        let allowed = mask.map_or(true, |m| m[idx] != 0);
        if allowed {
            let exp_val = ((logit / temperature) - max_valid).exp();
            probs[idx] = exp_val;
            sum += exp_val;
        }
    }

    if !sum.is_finite() || sum <= 0.0 {
        return Err(FallbackCause::InvalidFloat);
    }

    for p in &mut probs {
        *p /= sum;
    }
    Ok(probs)
}

/// Computes Shannon entropy $-\sum p \ln p$ in nats over a probability distribution.
pub fn shannon_entropy(probs: &[f32]) -> f32 {
    probs
        .iter()
        .filter(|&&p| p > 0.0 && p.is_finite())
        .map(|&p| -p * p.ln())
        .sum()
}

fn build_discrete_record(
    spec: &BotSpec,
    branch_index: usize,
    chosen_action: i32,
    probs: Vec<f32>,
    mask: Option<&[u8]>,
    inspect_level: InspectLevel,
    top_k: usize,
) -> Option<DiscreteBranchRecord> {
    if inspect_level == InspectLevel::Off {
        return None;
    }

    let chosen_idx = usize::try_from(chosen_action).ok();
    let chosen_prob = chosen_idx.and_then(|i| probs.get(i).copied()).unwrap_or(0.0);
    let chosen_label = chosen_idx.and_then(|i| spec.label_for(branch_index, i));
    let entropy = shannon_entropy(&probs);

    let mut ranked: Vec<ActionProbEntry> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| ActionProbEntry {
            action: i as i32,
            label: spec.label_for(branch_index, i),
            prob: p,
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.prob
            .total_cmp(&a.prob)
            .then_with(|| a.action.cmp(&b.action))
    });
    ranked.truncate(top_k.max(1));

    let (full_probs, full_mask) = if inspect_level == InspectLevel::FullDistribution {
        (Some(probs), mask.map(|m| m.to_vec()))
    } else {
        (None, None)
    };

    Some(DiscreteBranchRecord {
        branch_index,
        chosen_action,
        chosen_label,
        chosen_prob,
        entropy,
        top_k: ranked,
        probs: full_probs,
        action_mask: full_mask,
    })
}

/// Selects a discrete action from `logits` and `mask` using `mode` and deterministic `rng`.
#[allow(clippy::too_many_arguments)]
pub fn select_discrete_branch(
    spec: &BotSpec,
    branch_index: usize,
    logits: &[f32],
    mask: Option<&[u8]>,
    mode: PolicyMode,
    rng: &mut ChaCha8Rng,
    inspect_level: InspectLevel,
    top_k: usize,
) -> (i32, DecisionReason, Option<DiscreteBranchRecord>) {
    let fallback_action = spec
        .default_safe_action
        .discrete
        .get(branch_index)
        .copied()
        .unwrap_or(0);

    let (effective_temp, is_greedy) = match mode {
        PolicyMode::Greedy => (1.0f32, true),
        PolicyMode::Stochastic { temperature } => {
            if !temperature.is_finite() {
                let rec = build_discrete_record(
                    spec,
                    branch_index,
                    fallback_action,
                    vec![0.0; logits.len()],
                    mask,
                    inspect_level,
                    top_k,
                );
                return (
                    fallback_action,
                    DecisionReason::Fallback(FallbackCause::InvalidFloat),
                    rec,
                );
            }
            if temperature <= 1e-4 {
                (1.0f32, true)
            } else {
                (temperature, false)
            }
        }
    };

    let probs = match masked_softmax(logits, mask, effective_temp) {
        Ok(p) => p,
        Err(cause) => {
            let rec = build_discrete_record(
                spec,
                branch_index,
                fallback_action,
                vec![0.0; logits.len()],
                mask,
                inspect_level,
                top_k,
            );
            return (fallback_action, DecisionReason::Fallback(cause), rec);
        }
    };

    let (chosen_idx, reason) = if is_greedy {
        let best_idx = probs
            .iter()
            .enumerate()
            .filter(|(i, _)| mask.map_or(true, |m| m[*i] != 0))
            .max_by(|(ia, pa), (ib, pb)| pa.total_cmp(pb).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        (best_idx, DecisionReason::GreedyMaxProb)
    } else {
        let u: f32 = rng.gen();
        let mut cdf = 0.0f32;
        let mut picked = None;
        for (idx, &p) in probs.iter().enumerate() {
            if mask.map_or(true, |m| m[idx] != 0) {
                cdf += p;
                if u <= cdf {
                    picked = Some(idx);
                    break;
                }
            }
        }
        let final_idx = picked.unwrap_or_else(|| {
            probs
                .iter()
                .enumerate()
                .filter(|(i, _)| mask.map_or(true, |m| m[*i] != 0))
                .max_by(|(ia, pa), (ib, pb)| pa.total_cmp(pb).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });
        (final_idx, DecisionReason::SampledByProbability)
    };

    let action = chosen_idx as i32;
    let rec = build_discrete_record(
        spec,
        branch_index,
        action,
        probs,
        mask,
        inspect_level,
        top_k,
    );
    (action, reason, rec)
}

fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f32 {
    let u1: f32 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

/// Samples or picks greedy continuous actions from `(mean, log_std)`, clamping to spec bounds.
pub fn sample_continuous(
    spec: &BotSpec,
    mean: &[f32],
    log_std: &[f32],
    mode: PolicyMode,
    rng: &mut ChaCha8Rng,
    inspect_level: InspectLevel,
) -> (Vec<f32>, DecisionReason, Option<ContinuousDecisionRecord>) {
    let dim = spec.continuous_dim();
    let fallback = spec.default_safe_action.continuous.clone();

    if dim == 0 || mean.len() != dim || log_std.len() != dim {
        return (
            fallback,
            DecisionReason::Fallback(FallbackCause::DimensionMismatch),
            None,
        );
    }

    if mean.iter().chain(log_std.iter()).any(|v| !v.is_finite()) {
        let rec = (inspect_level != InspectLevel::Off).then(|| ContinuousDecisionRecord {
            mean: mean.to_vec(),
            std: vec![0.0; dim],
            sampled_action: fallback.clone(),
            log_prob: f32::NEG_INFINITY,
        });
        return (
            fallback,
            DecisionReason::Fallback(FallbackCause::InvalidFloat),
            rec,
        );
    }

    let Some((low, high)) = spec.action_spec.continuous_bounds() else {
        return (
            fallback,
            DecisionReason::Fallback(FallbackCause::DimensionMismatch),
            None,
        );
    };

    let (temp, is_greedy) = match mode {
        PolicyMode::Greedy => (1.0f32, true),
        PolicyMode::Stochastic { temperature } => {
            if !temperature.is_finite() {
                return (
                    fallback,
                    DecisionReason::Fallback(FallbackCause::InvalidFloat),
                    None,
                );
            }
            if temperature <= 1e-4 {
                (1.0f32, true)
            } else {
                (temperature, false)
            }
        }
    };

    let mut stds = Vec::with_capacity(dim);
    let mut actions = Vec::with_capacity(dim);
    let mut log_prob = 0.0f32;
    let half_ln_tau = 0.5 * TAU.ln();

    for i in 0..dim {
        let std_val = log_std[i].clamp(-20.0, 2.0).exp() * temp;
        stds.push(std_val);

        let raw = if is_greedy {
            mean[i]
        } else {
            mean[i] + std_val * sample_standard_normal(rng)
        };
        let clamped = raw.clamp(low[i], high[i]);
        actions.push(clamped);

        let z = (clamped - mean[i]) / std_val.max(1e-6);
        log_prob += -0.5 * z * z - std_val.max(1e-6).ln() - half_ln_tau;
    }

    let reason = if is_greedy {
        DecisionReason::GreedyMaxProb
    } else {
        DecisionReason::SampledByProbability
    };

    let rec = (inspect_level != InspectLevel::Off).then(|| ContinuousDecisionRecord {
        mean: mean.to_vec(),
        std: stds,
        sampled_action: actions.clone(),
        log_prob,
    });

    (actions, reason, rec)
}
