"""Tests for PyTorch ActorCritic networks, RunningMeanStd, and ONNX parity export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from gamebot_train.export import export_policy_to_onnx
from gamebot_train.networks import ActorCritic, PolicyExportWrapper, RunningMeanStd
from gamebot_train.spec import (
    BotManifest,
    BotSpec,
    ContinuousActionSpec,
    DefaultSafeAction,
    DiscreteActionSpec,
    HybridActionSpec,
)


def test_actor_critic_supports_discrete_masked_continuous_and_hybrid() -> None:
    torch.manual_seed(0)
    disc_spec = BotSpec(
        obs_dim=4,
        action_spec=DiscreteActionSpec(n=3),
        action_labels=["wait", "move", "attack"],
        default_safe_action=DefaultSafeAction(discrete=[0], continuous=[]),
    )
    ac_disc = ActorCritic(disc_spec, hidden_sizes=(16, 16))
    obs = torch.randn(6, 4)
    masks = torch.tensor([[1, 0, 0]] * 6, dtype=torch.uint8)
    d_act, c_act, log_prob, entropy, value = ac_disc.get_action_and_value(obs, masks)
    assert d_act.shape == (6, 1)
    assert c_act.shape == (6, 0)
    assert torch.all(d_act == 0)
    assert torch.all(torch.isfinite(log_prob))
    assert torch.all(torch.isfinite(entropy))
    assert value.shape == (6,)

    cont_spec = BotSpec(
        obs_dim=4,
        action_spec=ContinuousActionSpec(dim=2, low=[-1.0, 0.0], high=[1.0, 2.0]),
        default_safe_action=DefaultSafeAction(discrete=[], continuous=[0.0, 1.0]),
    )
    ac_cont = ActorCritic(cont_spec, hidden_sizes=(16, 16))
    d2, c2, lp2, ent2, _ = ac_cont.get_action_and_value(obs, torch.zeros((6, 0), dtype=torch.uint8))
    assert d2.shape == (6, 0)
    assert c2.shape == (6, 2)
    assert torch.all(torch.isfinite(lp2))
    assert torch.all(torch.isfinite(ent2))

    rms = RunningMeanStd(4)
    rms.update(np.array([[2.0, 4.0, 6.0, 8.0], [4.0, 6.0, 8.0, 10.0]], dtype=np.float32))
    normed = rms(torch.tensor([[3.0, 5.0, 7.0, 9.0]], dtype=torch.float32))
    assert torch.allclose(normed, torch.zeros((1, 4)), atol=1e-4)


def test_export_onnx_embeds_normalization_and_passes_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    hybrid_spec = BotSpec(
        obs_dim=4,
        action_spec=HybridActionSpec(
            discrete_branches=[2],
            continuous_dim=2,
            low=[-1.0, -1.0],
            high=[1.0, 1.0],
        ),
        action_labels=["idle", "dash"],
        default_safe_action=DefaultSafeAction(discrete=[0], continuous=[0.0, 0.0]),
    )
    ac = ActorCritic(hybrid_spec, hidden_sizes=(16, 16))
    ac.obs_rms.update(np.random.default_rng(1).normal(5.0, 2.5, size=(64, 4)).astype(np.float32))

    manifest_path = export_policy_to_onnx(ac, hybrid_spec, tmp_path, metadata={"test": True})
    assert manifest_path.exists()
    model_path = tmp_path / "model.onnx"
    assert model_path.exists()
    assert not (tmp_path / "model.onnx.data").exists()

    manifest = BotManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest.model_sha256) == 64

    wrapper = PolicyExportWrapper(ac).eval()
    sess = ort.InferenceSession(model_path.as_posix(), providers=["CPUExecutionProvider"])

    for batch in (1, 17):
        x = np.random.default_rng(batch).normal(5.0, 2.5, size=(batch, 4)).astype(np.float32)
        with torch.no_grad():
            t_logits, t_mean, t_log_std = wrapper(torch.from_numpy(x))
        o_logits, o_mean, o_log_std = sess.run(["logits", "mean", "log_std"], {"obs": x})
        assert np.allclose(t_logits.numpy(), o_logits, atol=1e-5)
        assert np.allclose(t_mean.numpy(), o_mean, atol=1e-5)
        assert np.allclose(t_log_std.numpy(), o_log_std, atol=1e-5)
