"""Multi-agent masked PPO trainer supporting discrete, continuous, hybrid, and self-play."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from gamebot_train.bridge import StepBatch
from gamebot_train.networks import ActorCritic
from gamebot_train.spec import BotSpec


class VecEnvProtocol(Protocol):
    spec: BotSpec
    total_agents: int

    def reset(self) -> StepBatch: ...

    def step(
        self,
        discrete: npt.NDArray[np.int32],
        continuous: npt.NDArray[np.float32],
    ) -> StepBatch: ...

    def close(self) -> None: ...


@dataclass
class PPOConfig:
    total_steps: int = 50_000
    rollout_steps: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    num_minibatches: int = 4
    update_epochs: int = 4
    hidden_sizes: tuple[int, ...] = (64, 64)
    seed: int = 0
    device: str = "cpu"
    self_play: bool = False
    self_play_interval_updates: int = 5


@dataclass
class TrainMetrics:
    update: int
    env_steps: int
    mean_step_reward: float
    policy_loss: float
    value_loss: float
    entropy: float


@dataclass
class TrainResult:
    model: ActorCritic
    history: list[TrainMetrics] = field(default_factory=list)
    checkpoints: list[dict[str, torch.Tensor]] = field(default_factory=list)


def train_ppo(env: VecEnvProtocol, config: PPOConfig) -> TrainResult:
    """Trains an [`ActorCritic`] policy on a multi-agent vectorized environment with PPO."""
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    device = torch.device(config.device)
    spec = env.spec
    num_agents = env.total_agents
    num_steps = config.rollout_steps
    batch_size = num_steps * num_agents
    minibatch_size = max(1, batch_size // max(1, config.num_minibatches))
    num_updates = max(1, config.total_steps // batch_size)

    model = ActorCritic(spec, hidden_sizes=config.hidden_sizes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    obs_buf = torch.zeros((num_steps, num_agents, spec.obs_dim), dtype=torch.float32, device=device)
    mask_buf = torch.zeros(
        (num_steps, num_agents, spec.action_mask_size), dtype=torch.uint8, device=device
    )
    disc_buf = torch.zeros(
        (num_steps, num_agents, spec.num_discrete_branches), dtype=torch.int32, device=device
    )
    cont_buf = torch.zeros(
        (num_steps, num_agents, spec.continuous_dim), dtype=torch.float32, device=device
    )
    logprob_buf = torch.zeros((num_steps, num_agents), dtype=torch.float32, device=device)
    reward_buf = torch.zeros((num_steps, num_agents), dtype=torch.float32, device=device)
    done_buf = torch.zeros((num_steps, num_agents), dtype=torch.float32, device=device)
    value_buf = torch.zeros((num_steps, num_agents), dtype=torch.float32, device=device)

    snap = env.reset()
    model.obs_rms.update(snap.obs)
    next_obs = torch.from_numpy(snap.obs).to(device)
    next_masks = torch.from_numpy(snap.masks).to(device)
    next_done = torch.zeros(num_agents, dtype=torch.float32, device=device)

    history: list[TrainMetrics] = []
    checkpoints: list[dict[str, torch.Tensor]] = []
    rng = np.random.default_rng(config.seed)

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / num_updates
        optimizer.param_groups[0]["lr"] = config.learning_rate * max(0.1, frac)

        for step in range(num_steps):
            obs_buf[step] = next_obs
            mask_buf[step] = next_masks
            done_buf[step] = next_done

            with torch.no_grad():
                d_act, c_act, lp, _, val = model.get_action_and_value(next_obs, next_masks)
            disc_buf[step] = d_act
            cont_buf[step] = c_act
            logprob_buf[step] = lp
            value_buf[step] = val

            step_snap = env.step(
                d_act.detach().cpu().numpy(),
                c_act.detach().cpu().numpy(),
            )
            model.obs_rms.update(step_snap.obs)
            reward_buf[step] = torch.from_numpy(step_snap.rewards).to(device)
            next_obs = torch.from_numpy(step_snap.obs).to(device)
            next_masks = torch.from_numpy(step_snap.masks).to(device)
            next_done = torch.from_numpy(
                ((step_snap.terminated | step_snap.truncated) != 0).astype(np.float32)
            ).to(device)

        with torch.no_grad():
            next_value = model.get_value(next_obs)
            advantages = torch.zeros_like(reward_buf)
            last_gae = torch.zeros(num_agents, dtype=torch.float32, device=device)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    next_val = next_value
                else:
                    next_non_terminal = 1.0 - done_buf[t + 1]
                    next_val = value_buf[t + 1]
                delta = reward_buf[t] + config.gamma * next_val * next_non_terminal - value_buf[t]
                last_gae = delta + config.gamma * config.gae_lambda * next_non_terminal * last_gae
                advantages[t] = last_gae
            returns = advantages + value_buf

        b_obs = obs_buf.reshape((batch_size, spec.obs_dim))
        b_masks = mask_buf.reshape((batch_size, spec.action_mask_size))
        b_disc = disc_buf.reshape((batch_size, spec.num_discrete_branches))
        b_cont = cont_buf.reshape((batch_size, spec.continuous_dim))
        b_logprobs = logprob_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        inds = np.arange(batch_size)
        last_pg = 0.0
        last_vf = 0.0
        last_ent = 0.0

        for _ in range(config.update_epochs):
            rng.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = torch.from_numpy(inds[start : start + minibatch_size]).long().to(device)
                _, _, new_lp, ent, new_val = model.get_action_and_value(
                    b_obs[mb_inds],
                    b_masks[mb_inds],
                    b_disc[mb_inds],
                    b_cont[mb_inds],
                )
                log_ratio = new_lp - b_logprobs[mb_inds]
                ratio = log_ratio.exp()

                mb_adv = b_advantages[mb_inds]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_val - b_returns[mb_inds]) ** 2).mean()
                entropy_loss = ent.mean()

                loss = pg_loss - config.ent_coef * entropy_loss + config.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()

                last_pg = float(pg_loss.item())
                last_vf = float(v_loss.item())
                last_ent = float(entropy_loss.item())

        if config.self_play and update % max(1, config.self_play_interval_updates) == 0:
            checkpoints.append(copy.deepcopy(model.state_dict()))

        history.append(
            TrainMetrics(
                update=update,
                env_steps=update * batch_size,
                mean_step_reward=float(reward_buf.mean().item()),
                policy_loss=last_pg,
                value_loss=last_vf,
                entropy=last_ent,
            )
        )

    return TrainResult(model=model, history=history, checkpoints=checkpoints)
