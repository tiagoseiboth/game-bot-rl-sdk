"""Integration tests for Counter-Strike 2 tactical scenario (`cs2_bench`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gamebot_train.bridge import ExternalBridgeEnv, VectorizedBridgeEnv
from gamebot_train.ppo import PPOConfig, train_ppo

REPO_ROOT = Path(__file__).resolve().parents[2]
CS2_EXE = REPO_ROOT / "target" / "cs2_bench" / "cs2_bench.exe"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.decision_inspector_ui.server import discover_logs


@pytest.mark.skipif(not CS2_EXE.exists(), reason="cs2_bench.exe must be compiled first")
def test_cs2_combat_bridge_multi_agent_tensors() -> None:
    with VectorizedBridgeEnv([str(CS2_EXE), "--mode", "bridge-combat"], num_workers=1, base_seed=7) as env:
        assert env.spec.obs_dim == 64
        assert env.spec.action_mask_size == 8
        assert env.spec.continuous_dim == 4
        assert env.total_agents == 2

        batch = env.reset()
        assert batch.obs.shape == (2, 64)
        assert batch.masks.shape == (2, 8)
        assert np.all(batch.masks[:, 0] == 1)

        disc = np.zeros((2, 1), dtype=np.int32)
        cont = np.array([[1.0, 0.0, 1.0, 0.0], [0.5, -0.5, 1.0, 0.0]], dtype=np.float32)
        stepped = env.step(disc, cont)
        assert stepped.obs.shape == (2, 64)
        assert np.all(np.isfinite(stepped.obs))
        assert np.all(np.isfinite(stepped.rewards))


@pytest.mark.skipif(not CS2_EXE.exists(), reason="cs2_bench.exe must be compiled first")
def test_cs2_nonblocking_bridge_trains_with_external_env() -> None:
    proc = subprocess.Popen(
        [str(CS2_EXE), "--mode", "bridge-nonblocking", "--port", "0", "--steps-per-frame", "8"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    port: int | None = None
    for _ in range(50):
        line = proc.stdout.readline()
        if not line:
            break
        if line.strip().startswith("READY "):
            port = int(line.strip().split()[1])
            break
    assert port is not None and port > 0

    try:
        with ExternalBridgeEnv(host="127.0.0.1", port=port, base_seed=3) as env:
            assert env.total_agents == 2
            cfg = PPOConfig(
                total_steps=64,
                rollout_steps=16,
                num_minibatches=2,
                update_epochs=2,
                hidden_sizes=(32, 32),
                seed=2,
            )
            res = train_ppo(env, cfg)
            assert len(res.history) >= 1
            assert np.isfinite(res.history[-1].mean_step_reward)
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_inspector_classifies_cs2_logs(tmp_path: Path) -> None:
    cs2_dir = tmp_path / "cs2_bench"
    cs2_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "combat_decisions.jsonl",
        "buy_decisions.jsonl",
        "interactive_combat.jsonl",
        "interactive_buy.jsonl",
    ):
        (cs2_dir / fname).write_text('{"tick":0}\n', encoding="utf-8")

    logs = discover_logs(tmp_path)
    titles = {item["rel_path"]: item["title"] for item in logs}
    assert "Counter-Strike 2" in titles["cs2_bench/combat_decisions.jsonl"]
    assert "Counter-Strike 2" in titles["cs2_bench/buy_decisions.jsonl"]
    assert "Counter-Strike 2" in titles["cs2_bench/interactive_combat.jsonl"]
    assert "Counter-Strike 2" in titles["cs2_bench/interactive_buy.jsonl"]
