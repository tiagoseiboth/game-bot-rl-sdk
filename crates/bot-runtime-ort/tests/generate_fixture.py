"""Generates deterministic discrete and hybrid ONNX policy fixtures for bot-runtime-ort tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class DiscreteTestPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 8),
            nn.Tanh(),
            nn.Linear(8, 3),
        )
        with torch.no_grad():
            self.net[0].weight.copy_(
                torch.tensor(
                    [
                        [0.4, -0.2, 0.1, 0.3],
                        [-0.5, 0.7, 0.2, -0.1],
                        [0.3, 0.1, -0.6, 0.5],
                        [0.2, -0.4, 0.8, 0.2],
                        [-0.1, 0.3, -0.2, 0.6],
                        [0.6, 0.5, 0.1, -0.4],
                        [-0.3, -0.6, 0.4, 0.2],
                        [0.1, 0.2, 0.3, -0.5],
                    ],
                    dtype=torch.float32,
                )
            )
            self.net[0].bias.fill_(0.05)
            self.net[2].weight.copy_(
                torch.tensor(
                    [
                        [0.2, -0.3, 0.5, 0.1, -0.2, 0.4, 0.1, -0.1],
                        [-0.4, 0.6, -0.1, 0.3, 0.5, -0.2, 0.3, 0.2],
                        [0.7, 0.2, -0.4, 0.5, -0.3, 0.6, -0.5, 0.4],
                    ],
                    dtype=torch.float32,
                )
            )
            self.net[2].bias.copy_(torch.tensor([0.1, -0.1, 0.2], dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class HybridTestPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(4, 8),
            nn.Tanh(),
        )
        self.logits_head = nn.Linear(8, 2)
        self.mean_head = nn.Linear(8, 2)
        self.log_std = nn.Parameter(torch.tensor([-0.5, -0.8], dtype=torch.float32))

        torch.manual_seed(1234)
        for m in (self.trunk[0], self.logits_head, self.mean_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        logits = self.logits_head(h)
        mean = self.mean_head(h)
        log_std = self.log_std.unsqueeze(0).expand(obs.shape[0], -1)
        return logits, mean, log_std


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_discrete(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = DiscreteTestPolicy().eval()
    model_path = out_dir / "model.onnx"

    dummy = torch.zeros((2, 4), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        model_path.as_posix(),
        input_names=["obs"],
        output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )

    obs_b2 = np.array(
        [[1.0, 0.2, -0.5, 0.3], [-0.8, 0.6, 0.4, -0.2]],
        dtype=np.float32,
    )
    obs_b8 = np.tile(obs_b2, (4, 1))

    with torch.no_grad():
        ref_b2 = model(torch.from_numpy(obs_b2)).numpy()
        ref_b8 = model(torch.from_numpy(obs_b8)).numpy()

    sess = ort.InferenceSession(model_path.as_posix(), providers=["CPUExecutionProvider"])
    ort_b2 = sess.run(["logits"], {"obs": obs_b2})[0]
    ort_b8 = sess.run(["logits"], {"obs": obs_b8})[0]
    assert np.allclose(ref_b2, ort_b2, atol=1e-5)
    assert np.allclose(ref_b8, ort_b8, atol=1e-5)

    manifest = {
        "schema_version": 1,
        "model_file": "model.onnx",
        "model_sha256": sha256_file(model_path),
        "spec": {
            "obs_dim": 4,
            "action_spec": {"kind": "Discrete", "n": 3},
            "action_labels": ["wait", "move", "attack"],
            "default_safe_action": {"discrete": [0], "continuous": []},
        },
        "metadata": {"fixture": "discrete"},
    }
    (out_dir / "bot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "reference.json").write_text(
        json.dumps(
            {
                "obs_b2": obs_b2.flatten().tolist(),
                "logits_b2": ref_b2.flatten().tolist(),
                "obs_b8": obs_b8.flatten().tolist(),
                "logits_b8": ref_b8.flatten().tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def export_hybrid(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = HybridTestPolicy().eval()
    model_path = out_dir / "model.onnx"

    dummy = torch.zeros((2, 4), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        model_path.as_posix(),
        input_names=["obs"],
        output_names=["logits", "mean", "log_std"],
        dynamic_axes={
            "obs": {0: "batch"},
            "logits": {0: "batch"},
            "mean": {0: "batch"},
            "log_std": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
    )

    obs_b3 = np.array(
        [
            [0.5, -0.3, 0.2, 0.8],
            [-0.4, 0.9, -0.1, 0.2],
            [0.0, 0.1, -0.7, -0.5],
        ],
        dtype=np.float32,
    )
    with torch.no_grad():
        logits, mean, log_std = model(torch.from_numpy(obs_b3))
        ref_logits = logits.numpy()
        ref_mean = mean.numpy()
        ref_log_std = log_std.numpy()

    sess = ort.InferenceSession(model_path.as_posix(), providers=["CPUExecutionProvider"])
    ort_logits, ort_mean, ort_log_std = sess.run(
        ["logits", "mean", "log_std"], {"obs": obs_b3}
    )
    assert np.allclose(ref_logits, ort_logits, atol=1e-5)
    assert np.allclose(ref_mean, ort_mean, atol=1e-5)
    assert np.allclose(ref_log_std, ort_log_std, atol=1e-5)

    manifest = {
        "schema_version": 1,
        "model_file": "model.onnx",
        "model_sha256": sha256_file(model_path),
        "spec": {
            "obs_dim": 4,
            "action_spec": {
                "kind": "Hybrid",
                "discrete_branches": [2],
                "continuous_dim": 2,
                "low": [-1.0, -1.0],
                "high": [1.0, 1.0],
            },
            "action_labels": ["idle", "dash"],
            "default_safe_action": {"discrete": [0], "continuous": [0.0, 0.0]},
        },
        "metadata": {"fixture": "hybrid"},
    }
    (out_dir / "bot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "reference.json").write_text(
        json.dumps(
            {
                "obs_b3": obs_b3.flatten().tolist(),
                "logits_b3": ref_logits.flatten().tolist(),
                "mean_b3": ref_mean.flatten().tolist(),
                "log_std_b3": ref_log_std.flatten().tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[3] / "target" / "test_fixtures" / "ort"
    export_discrete(base / "discrete")
    export_hybrid(base / "hybrid")
    print(f"Generated ONNX test fixtures in {base}")
