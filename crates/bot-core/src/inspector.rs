use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Identifies which inference backend executed a model pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendKind {
    Cpu,
    DirectMl,
    Stub,
}

/// Action selection mode applied to raw policy outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PolicyMode {
    Greedy,
    Stochastic { temperature: f32 },
}

/// Controls the detail level recorded by [`DecisionInspector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InspectLevel {
    Off,
    Summary,
    FullDistribution,
}

/// Specific safety fallback trigger recorded when normal policy inference cannot proceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallbackCause {
    InvalidFloat,
    AllActionsMasked,
    BackendError,
    DimensionMismatch,
}

/// Explains why a bot emitted a given action on a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionReason {
    GreedyMaxProb,
    SampledByProbability,
    ReusedBetweenDecisionTicks,
    Fallback(FallbackCause),
}

/// Single candidate entry in a discrete action probability summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionProbEntry {
    pub action: i32,
    pub label: Option<String>,
    pub prob: f32,
}

/// Probability and entropy breakdown for a single discrete action head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscreteBranchRecord {
    pub branch_index: usize,
    pub chosen_action: i32,
    pub chosen_label: Option<String>,
    pub chosen_prob: f32,
    pub entropy: f32,
    pub top_k: Vec<ActionProbEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probs: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_mask: Option<Vec<u8>>,
}

/// Distribution statistics for continuous action heads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousDecisionRecord {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub sampled_action: Vec<f32>,
    pub log_prob: f32,
}

/// Structured audit record of a single agent's decision on a tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub tick: u64,
    pub agent_id: u64,
    pub backend_used: BackendKind,
    pub latency_us: u32,
    pub policy_mode: PolicyMode,
    pub reason: DecisionReason,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discrete_branches: Vec<DiscreteBranchRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuous: Option<ContinuousDecisionRecord>,
}

pub type DecisionCallback = Arc<dyn Fn(&DecisionRecord) + Send + Sync>;

/// Configuration for [`DecisionInspector`].
#[derive(Debug, Clone)]
pub struct InspectorConfig {
    pub level: InspectLevel,
    pub ring_capacity: usize,
    pub top_k: usize,
    pub jsonl_path: Option<PathBuf>,
    pub agent_filter: Option<Vec<u64>>,
    pub tick_stride: u64,
}

impl Default for InspectorConfig {
    fn default() -> Self {
        Self {
            level: InspectLevel::Off,
            ring_capacity: 256,
            top_k: 3,
            jsonl_path: None,
            agent_filter: None,
            tick_stride: 1,
        }
    }
}

/// Records probability-based decision logs into a bounded ring buffer, optional JSONL file, and callback.
pub struct DecisionInspector {
    config: InspectorConfig,
    ring: VecDeque<DecisionRecord>,
    writer: Option<BufWriter<File>>,
    callback: Option<DecisionCallback>,
}

impl DecisionInspector {
    pub fn new(
        config: InspectorConfig,
        callback: Option<DecisionCallback>,
    ) -> Result<Self, CoreError> {
        let writer = if let Some(path) = &config.jsonl_path {
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            Some(BufWriter::new(file))
        } else {
            None
        };

        Ok(Self {
            ring: VecDeque::with_capacity(config.ring_capacity),
            config,
            writer,
            callback,
        })
    }

    pub fn level(&self) -> InspectLevel {
        self.config.level
    }

    pub fn top_k(&self) -> usize {
        self.config.top_k
    }

    /// Fast-path check so `InspectLevel::Off` performs zero record construction work.
    pub fn is_enabled_for(&self, tick: u64, agent_id: u64) -> bool {
        if self.config.level == InspectLevel::Off {
            return false;
        }
        let stride = self.config.tick_stride.max(1);
        if !tick.is_multiple_of(stride) {
            return false;
        }
        if let Some(filter) = &self.config.agent_filter {
            return filter.contains(&agent_id);
        }
        true
    }

    /// Appends a decision record to all configured sinks.
    pub fn record(&mut self, record: DecisionRecord) {
        if self.config.level == InspectLevel::Off {
            return;
        }
        if let Some(cb) = &self.callback {
            cb(&record);
        }
        if let Some(writer) = &mut self.writer {
            if let Ok(line) = serde_json::to_string(&record) {
                let _ = writeln!(writer, "{line}");
            }
        }
        if self.config.ring_capacity > 0 {
            if self.ring.len() == self.config.ring_capacity {
                self.ring.pop_front();
            }
            self.ring.push_back(record);
        }
    }

    pub fn recent(&self) -> &VecDeque<DecisionRecord> {
        &self.ring
    }

    pub fn clear(&mut self) {
        self.ring.clear();
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if let Some(writer) = &mut self.writer {
            writer.flush()?;
        }
        Ok(())
    }
}

impl Drop for DecisionInspector {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}
