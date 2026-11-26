"""Smoke test verifying masked multi-agent PPO learns on an in-memory environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from gamebot_train.bridge import StepBatch
from gamebot_train.export import export_policy_to_onnx
from gamebot_train.ppo import PPOConfig, train_ppo
from gamebot_train.spec import BotSpec, DefaultSafeAction, DiscreteActionSpec


class ToyMaskedMultiAgentEnv:
    """2 agents per step: obs encodes target action index; action 2 is masked on half the steps."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.spec = BotSpec(
            obs_dim=4,
            action_spec=DiscreteActionSpec(n=3),
            action_labels=["a0", "a1", "a2"],
            default_safe_action=DefaultSafeAction(discrete=[0], continuous=[]),
        )
        self.total_agents = 8
        self._targets = np.zeros(self.total_agents, dtype=np.int32)
        self._masks = np.ones((self.total_agents, 3), dtype=np.uint8)
        self._step = 0

    def _make_obs(self) -> npt.NDArray[np.float32]:
        obs = np.zeros((self.total_agents, 4), dtype=np.float32)
        for i, tgt in enumerate(self._targets):
            obs[i, tgt] = 1.0
            obs[i, 3] = float(self._masks[i, 2])
        return obs

    def _sample_state(self) -> None:
        self._masks.fill(1)
        mask_a2 = self.rng.integers(0, 2, size=self.total_agents, dtype=np.uint8)
        self._masks[:, 2] = mask_a2
        for i in range(self.total_agents):
            allowed = [0, 1, 2] if self._masks[i, 2] == 1 else [0, 1]
            self._targets[i] = int(self.rng.choice(allowed))

    def reset(self) -> StepBatch:
        self._step = 0
        self._sample_state()
        return StepBatch(
            agent_ids=np.arange(self.total_agents, dtype=np.uint64),
            obs=self._make_obs(),
            masks=self._masks.copy(),
            rewards=np.zeros(self.total_agents, dtype=np.float32),
            terminated=np.zeros(self.total_agents, dtype=np.uint8),
            truncated=np.zeros(self.total_agents, dtype=np.uint8),
        )

    def step(
        self,
        discrete: npt.NDArray[np.int32],
        continuous: npt.NDArray[np.float32],
    ) -> StepBatch:
        del continuous
        chosen = discrete[:, 0]
        # Verify PPO never outputs a masked action
        for i in range(self.total_agents):
            assert self._masks[i, int(chosen[i])] == 1
        rewards = np.where(chosen == self._targets, 1.0, -0.2).astype(np.float32)
        self._step += 1
        done = np.full(self.total_agents, 1 if self._step >= 16 else 0, dtype=np.uint8)
        if done[0] == 1:
            self._step = 0
        self._sample_state()
        return StepBatch(
            agent_ids=np.arange(self.total_agents, dtype=np.uint64),
            obs=self._make_obs(),
            masks=self._masks.copy(),
            rewards=rewards,
            terminated=done,
            truncated=np.zeros(self.total_agents, dtype=np.uint8),
        )

    def close(self) -> None:
        pass


def test_ppo_smoke_improves_reward_on_toy_multiagent_env(tmp_path: Path) -> None:
    env = ToyMaskedMultiAgentEnv(seed=123)
    cfg = PPOConfig(
        total_steps=6144,
        rollout_steps=64,
        num_minibatches=4,
        update_epochs=4,
        learning_rate=3e-3,
        hidden_sizes=(32, 32),
        seed=123,
    )
    result = train_ppo(env, cfg)
    assert len(result.history) >= 3
    first_reward = result.history[0].mean_step_reward
    final_reward = result.history[-1].mean_step_reward
    assert final_reward > first_reward + 0.4, f"initial={first_reward}, final={final_reward}"
    assert final_reward > 0.75

    manifest_path = export_policy_to_onnx(result.model, env.spec, tmp_path)
    assert manifest_path.exists()
