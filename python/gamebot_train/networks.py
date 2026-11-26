"""PyTorch actor-critic networks, RunningMeanStd normalization, and ONNX export wrapper."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from gamebot_train.spec import BotSpec


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(in_dim: int, hidden_sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_sizes:
        layers.append(_ortho_init(nn.Linear(cur, h)))
        layers.append(nn.Tanh())
        cur = h
    return nn.Sequential(*layers), cur


class RunningMeanStd(nn.Module):
    """Tracks running observation mean and variance and normalizes inputs inside ONNX."""

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, shape: int, epsilon: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(epsilon, dtype=torch.float32))

    @torch.no_grad()
    def update(self, obs: npt.NDArray[np.float32]) -> None:
        if obs.size == 0:
            return
        arr = obs.astype(np.float64, copy=False)
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])

        cur_mean = self.mean.detach().cpu().numpy().astype(np.float64)
        cur_var = self.var.detach().cpu().numpy().astype(np.float64)
        cur_count = float(self.count.item())

        if cur_count < 1e-2:
            new_mean = batch_mean
            new_var = batch_var
            tot_count = batch_count
        else:
            delta = batch_mean - cur_mean
            tot_count = cur_count + batch_count
            new_mean = cur_mean + delta * (batch_count / tot_count)
            m_a = cur_var * cur_count
            m_b = batch_var * batch_count
            m2 = m_a + m_b + np.square(delta) * (cur_count * batch_count / tot_count)
            new_var = m2 / tot_count

        self.mean.copy_(torch.from_numpy(new_mean.astype(np.float32)).to(self.mean.device))
        self.var.copy_(torch.from_numpy(np.maximum(new_var, 1e-6).astype(np.float32)).to(self.var.device))
        self.count.fill_(tot_count)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        normed = (obs - self.mean) / torch.sqrt(self.var + 1e-8)
        return torch.clamp(normed, -10.0, 10.0)


class ActorCritic(nn.Module):
    """Modular MLP actor-critic supporting Discrete, MultiDiscrete, Continuous, and Hybrid spaces."""

    def __init__(self, spec: BotSpec, hidden_sizes: tuple[int, ...] = (64, 64)) -> None:
        super().__init__()
        self.spec = spec
        self.obs_rms = RunningMeanStd(spec.obs_dim)

        self.actor_trunk, actor_out = _build_mlp(spec.obs_dim, hidden_sizes)
        self.critic_trunk, critic_out = _build_mlp(spec.obs_dim, hidden_sizes)
        self.critic_head = _ortho_init(nn.Linear(critic_out, 1), std=1.0)

        self.discrete_branches = spec.discrete_branches
        self.total_logits = spec.total_discrete_logits
        self.continuous_dim = spec.continuous_dim

        self.logits_head: nn.Linear | None = (
            _ortho_init(nn.Linear(actor_out, self.total_logits), std=0.01)
            if self.total_logits > 0
            else None
        )
        self.mean_head: nn.Linear | None = (
            _ortho_init(nn.Linear(actor_out, self.continuous_dim), std=0.01)
            if self.continuous_dim > 0
            else None
        )
        self.log_std: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.continuous_dim, dtype=torch.float32))
            if self.continuous_dim > 0
            else None
        )

    def forward_actor(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        norm_obs = self.obs_rms(obs)
        h = self.actor_trunk(norm_obs)
        logits = self.logits_head(h) if self.logits_head is not None else None
        if self.mean_head is not None and self.log_std is not None:
            mean = self.mean_head(h)
            clamped_log_std = torch.clamp(self.log_std, -5.0, 2.0)
            log_std = clamped_log_std.unsqueeze(0).expand(obs.shape[0], -1)
        else:
            mean = None
            log_std = None
        return logits, mean, log_std

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = self.obs_rms(obs)
        h = self.critic_trunk(norm_obs)
        val: torch.Tensor = self.critic_head(h).squeeze(-1)
        return val

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        masks: torch.Tensor,
        discrete_actions: torch.Tensor | None = None,
        continuous_actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = obs.shape[0]
        device = obs.device
        logits, mean, log_std = self.forward_actor(obs)
        value = self.get_value(obs)

        total_log_prob = torch.zeros(batch, dtype=torch.float32, device=device)
        total_entropy = torch.zeros(batch, dtype=torch.float32, device=device)

        if self.total_logits > 0 and logits is not None:
            sampled_branches: list[torch.Tensor] = []
            offset = 0
            for b_idx, b_size in enumerate(self.discrete_branches):
                b_logits = logits[:, offset : offset + b_size]
                b_mask = masks[:, offset : offset + b_size]
                # Guard against all-zero mask rows so Categorical never receives all -inf
                has_valid = b_mask.sum(dim=-1, keepdim=True) > 0
                safe_mask = torch.where(has_valid, b_mask, torch.ones_like(b_mask))
                masked_logits = b_logits.masked_fill(safe_mask == 0, -1e8)
                dist = Categorical(logits=masked_logits)

                if discrete_actions is None:
                    act: torch.Tensor = dist.sample()  # type: ignore[no-untyped-call]
                else:
                    act = discrete_actions[:, b_idx].long()
                sampled_branches.append(act.to(torch.int32))
                total_log_prob = total_log_prob + dist.log_prob(act)  # type: ignore[no-untyped-call]
                total_entropy = total_entropy + dist.entropy()  # type: ignore[no-untyped-call]
                offset += b_size
            out_discrete = torch.stack(sampled_branches, dim=1)
        else:
            out_discrete = torch.zeros((batch, 0), dtype=torch.int32, device=device)

        if self.continuous_dim > 0 and mean is not None and log_std is not None:
            std = torch.exp(log_std)
            c_dist = Normal(mean, std)
            if continuous_actions is None:
                raw_c: torch.Tensor = c_dist.sample()  # type: ignore[no-untyped-call]
                bounds = self.spec.continuous_bounds
                if bounds is not None:
                    lo = torch.tensor(bounds[0], dtype=torch.float32, device=device)
                    hi = torch.tensor(bounds[1], dtype=torch.float32, device=device)
                    out_continuous = torch.clamp(raw_c, lo, hi)
                else:
                    out_continuous = raw_c
            else:
                out_continuous = continuous_actions
            total_log_prob = total_log_prob + c_dist.log_prob(out_continuous).sum(dim=-1)  # type: ignore[no-untyped-call]
            total_entropy = total_entropy + c_dist.entropy().sum(dim=-1)  # type: ignore[no-untyped-call]
        else:
            out_continuous = torch.zeros((batch, 0), dtype=torch.float32, device=device)

        return out_discrete, out_continuous, total_log_prob, total_entropy, value


class PolicyExportWrapper(nn.Module):
    """Exports deterministic normalized actor outputs matching the Rust `OrtBackend` contract."""

    def __init__(self, actor_critic: ActorCritic) -> None:
        super().__init__()
        self.actor_critic = actor_critic

    def forward(self, obs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        logits, mean, log_std = self.actor_critic.forward_actor(obs)
        if logits is not None and mean is not None and log_std is not None:
            return (logits, mean, log_std)
        if logits is not None:
            return logits
        if mean is not None and log_std is not None:
            return (mean, log_std)
        raise RuntimeError("ActorCritic has neither discrete nor continuous heads")
