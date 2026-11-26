"""Pydantic models mirroring the Rust `bot-core` specification and manifest contracts."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

CURRENT_SCHEMA_VERSION = 1


class DiscreteActionSpec(BaseModel):
    kind: Literal["Discrete"] = "Discrete"
    n: int = Field(gt=0)


class MultiDiscreteActionSpec(BaseModel):
    kind: Literal["MultiDiscrete"] = "MultiDiscrete"
    branches: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_branches(self) -> MultiDiscreteActionSpec:
        if any(b <= 0 for b in self.branches):
            raise ValueError("all discrete branch sizes must be > 0")
        return self


class ContinuousActionSpec(BaseModel):
    kind: Literal["Continuous"] = "Continuous"
    dim: int = Field(gt=0)
    low: list[float]
    high: list[float]

    @model_validator(mode="after")
    def _check_bounds(self) -> ContinuousActionSpec:
        if len(self.low) != self.dim or len(self.high) != self.dim:
            raise ValueError("continuous low/high length must match dim")
        for lo, hi in zip(self.low, self.high, strict=True):
            if lo >= hi:
                raise ValueError(f"invalid continuous bounds [{lo}, {hi}]")
        return self


class HybridActionSpec(BaseModel):
    kind: Literal["Hybrid"] = "Hybrid"
    discrete_branches: list[int] = Field(min_length=1)
    continuous_dim: int = Field(gt=0)
    low: list[float]
    high: list[float]

    @model_validator(mode="after")
    def _check_hybrid(self) -> HybridActionSpec:
        if any(b <= 0 for b in self.discrete_branches):
            raise ValueError("all discrete branch sizes must be > 0")
        if len(self.low) != self.continuous_dim or len(self.high) != self.continuous_dim:
            raise ValueError("continuous low/high length must match continuous_dim")
        for lo, hi in zip(self.low, self.high, strict=True):
            if lo >= hi:
                raise ValueError(f"invalid continuous bounds [{lo}, {hi}]")
        return self


ActionSpec = Annotated[
    DiscreteActionSpec | MultiDiscreteActionSpec | ContinuousActionSpec | HybridActionSpec,
    Field(discriminator="kind"),
]


class DefaultSafeAction(BaseModel):
    discrete: list[int] = Field(default_factory=list)
    continuous: list[float] = Field(default_factory=list)


class BotSpec(BaseModel):
    obs_dim: int = Field(gt=0)
    action_spec: ActionSpec
    action_labels: list[str] = Field(default_factory=list)
    default_safe_action: DefaultSafeAction

    @property
    def discrete_branches(self) -> list[int]:
        if isinstance(self.action_spec, DiscreteActionSpec):
            return [self.action_spec.n]
        if isinstance(self.action_spec, MultiDiscreteActionSpec):
            return list(self.action_spec.branches)
        if isinstance(self.action_spec, HybridActionSpec):
            return list(self.action_spec.discrete_branches)
        return []

    @property
    def num_discrete_branches(self) -> int:
        return len(self.discrete_branches)

    @property
    def total_discrete_logits(self) -> int:
        return sum(self.discrete_branches)

    @property
    def action_mask_size(self) -> int:
        return self.total_discrete_logits

    @property
    def continuous_dim(self) -> int:
        if isinstance(self.action_spec, ContinuousActionSpec):
            return self.action_spec.dim
        if isinstance(self.action_spec, HybridActionSpec):
            return self.action_spec.continuous_dim
        return 0

    @property
    def continuous_bounds(self) -> tuple[list[float], list[float]] | None:
        if isinstance(self.action_spec, (ContinuousActionSpec, HybridActionSpec)):
            return list(self.action_spec.low), list(self.action_spec.high)
        return None


class BotManifest(BaseModel):
    schema_version: int = CURRENT_SCHEMA_VERSION
    model_file: str = "model.onnx"
    model_sha256: str
    spec: BotSpec
    metadata: dict[str, Any] = Field(default_factory=dict)
