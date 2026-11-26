use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Defines the action space supported by a bot policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum ActionSpec {
    Discrete {
        n: usize,
    },
    MultiDiscrete {
        branches: Vec<usize>,
    },
    Continuous {
        dim: usize,
        low: Vec<f32>,
        high: Vec<f32>,
    },
    Hybrid {
        discrete_branches: Vec<usize>,
        continuous_dim: usize,
        low: Vec<f32>,
        high: Vec<f32>,
    },
}

/// Safe fallback action guaranteed to be in-bounds when inference or masking fails.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DefaultSafeAction {
    #[serde(default)]
    pub discrete: Vec<i32>,
    #[serde(default)]
    pub continuous: Vec<f32>,
}

/// Engine-agnostic specification of a bot's observation, action, and safe fallback contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BotSpec {
    pub obs_dim: usize,
    pub action_spec: ActionSpec,
    #[serde(default)]
    pub action_labels: Vec<String>,
    pub default_safe_action: DefaultSafeAction,
}

fn validate_continuous_bounds(dim: usize, low: &[f32], high: &[f32]) -> Result<(), CoreError> {
    if dim == 0 {
        return Err(CoreError::InvalidSpec(
            "continuous dimension must be > 0".into(),
        ));
    }
    if low.len() != dim || high.len() != dim {
        return Err(CoreError::InvalidSpec(format!(
            "continuous bounds length mismatch: dim={dim}, low={}, high={}",
            low.len(),
            high.len()
        )));
    }
    for (idx, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(CoreError::InvalidSpec(format!(
                "invalid continuous bounds at index {idx}: [{lo}, {hi}]"
            )));
        }
    }
    Ok(())
}

fn validate_discrete_branches(branches: &[usize]) -> Result<(), CoreError> {
    if branches.is_empty() {
        return Err(CoreError::InvalidSpec(
            "discrete branch list must not be empty".into(),
        ));
    }
    for (idx, &size) in branches.iter().enumerate() {
        if size == 0 {
            return Err(CoreError::InvalidSpec(format!(
                "discrete branch {idx} must have size > 0"
            )));
        }
    }
    Ok(())
}

impl ActionSpec {
    /// Returns the number of choices for each discrete branch.
    pub fn discrete_branches(&self) -> &[usize] {
        match self {
            Self::Discrete { n } => std::slice::from_ref(n),
            Self::MultiDiscrete { branches } => branches,
            Self::Continuous { .. } => &[],
            Self::Hybrid {
                discrete_branches, ..
            } => discrete_branches,
        }
    }

    /// Number of discrete action heads.
    pub fn num_discrete_branches(&self) -> usize {
        self.discrete_branches().len()
    }

    /// Total number of discrete logits across all branches.
    pub fn total_discrete_logits(&self) -> usize {
        self.discrete_branches().iter().sum()
    }

    /// Expected length of the per-agent action mask slice.
    pub fn action_mask_size(&self) -> usize {
        self.total_discrete_logits()
    }

    /// Number of continuous action outputs.
    pub fn continuous_dim(&self) -> usize {
        match self {
            Self::Discrete { .. } | Self::MultiDiscrete { .. } => 0,
            Self::Continuous { dim, .. } => *dim,
            Self::Hybrid { continuous_dim, .. } => *continuous_dim,
        }
    }

    /// Returns `(low, high)` slices for continuous actions if present.
    pub fn continuous_bounds(&self) -> Option<(&[f32], &[f32])> {
        match self {
            Self::Discrete { .. } | Self::MultiDiscrete { .. } => None,
            Self::Continuous { low, high, .. } | Self::Hybrid { low, high, .. } => {
                Some((low.as_slice(), high.as_slice()))
            }
        }
    }

    /// Validates internal structural invariants of the action specification.
    pub fn validate(&self) -> Result<(), CoreError> {
        match self {
            Self::Discrete { n } => {
                if *n == 0 {
                    return Err(CoreError::InvalidSpec(
                        "Discrete action count n must be > 0".into(),
                    ));
                }
            }
            Self::MultiDiscrete { branches } => validate_discrete_branches(branches)?,
            Self::Continuous { dim, low, high } => validate_continuous_bounds(*dim, low, high)?,
            Self::Hybrid {
                discrete_branches,
                continuous_dim,
                low,
                high,
            } => {
                validate_discrete_branches(discrete_branches)?;
                validate_continuous_bounds(*continuous_dim, low, high)?;
            }
        }
        Ok(())
    }
}

impl BotSpec {
    /// Validates the observation size, action spec, labels, and default safe action.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.obs_dim == 0 {
            return Err(CoreError::InvalidSpec("obs_dim must be > 0".into()));
        }
        self.action_spec.validate()?;

        let total_logits = self.action_spec.total_discrete_logits();
        if !self.action_labels.is_empty() && self.action_labels.len() != total_logits {
            return Err(CoreError::InvalidSpec(format!(
                "action_labels length ({}) must be empty or equal total discrete logits ({total_logits})",
                self.action_labels.len()
            )));
        }

        let branches = self.action_spec.discrete_branches();
        if self.default_safe_action.discrete.len() != branches.len() {
            return Err(CoreError::InvalidSpec(format!(
                "default_safe_action.discrete length ({}) must equal discrete branch count ({})",
                self.default_safe_action.discrete.len(),
                branches.len()
            )));
        }
        for (branch_idx, (&action_val, &branch_size)) in self
            .default_safe_action
            .discrete
            .iter()
            .zip(branches.iter())
            .enumerate()
        {
            if action_val < 0 || (action_val as usize) >= branch_size {
                return Err(CoreError::InvalidSpec(format!(
                    "default_safe_action.discrete[{branch_idx}]={action_val} out of range [0, {branch_size})"
                )));
            }
        }

        let cont_dim = self.action_spec.continuous_dim();
        if self.default_safe_action.continuous.len() != cont_dim {
            return Err(CoreError::InvalidSpec(format!(
                "default_safe_action.continuous length ({}) must equal continuous_dim ({cont_dim})",
                self.default_safe_action.continuous.len()
            )));
        }
        if let Some((low, high)) = self.action_spec.continuous_bounds() {
            for (idx, ((&val, &lo), &hi)) in self
                .default_safe_action
                .continuous
                .iter()
                .zip(low.iter())
                .zip(high.iter())
                .enumerate()
            {
                if !val.is_finite() || val < lo || val > hi {
                    return Err(CoreError::InvalidSpec(format!(
                        "default_safe_action.continuous[{idx}]={val} out of bounds [{lo}, {hi}]"
                    )));
                }
            }
        }

        Ok(())
    }

    pub fn num_discrete_branches(&self) -> usize {
        self.action_spec.num_discrete_branches()
    }

    pub fn total_discrete_logits(&self) -> usize {
        self.action_spec.total_discrete_logits()
    }

    pub fn action_mask_size(&self) -> usize {
        self.action_spec.action_mask_size()
    }

    pub fn continuous_dim(&self) -> usize {
        self.action_spec.continuous_dim()
    }

    /// Resolves a human-readable label for `(branch_idx, action_idx)` when provided.
    pub fn label_for(&self, branch_idx: usize, action_idx: usize) -> Option<String> {
        if self.action_labels.is_empty() {
            return None;
        }
        let offset: usize = self
            .action_spec
            .discrete_branches()
            .iter()
            .take(branch_idx)
            .sum();
        self.action_labels.get(offset + action_idx).cloned()
    }
}
