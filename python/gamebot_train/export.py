"""Validated ONNX + SHA-256 `bot_manifest.json` exporter."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from gamebot_train.networks import ActorCritic, PolicyExportWrapper
from gamebot_train.spec import CURRENT_SCHEMA_VERSION, BotManifest, BotSpec


def export_policy_to_onnx(
    model: ActorCritic,
    spec: BotSpec,
    out_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Exports `model.onnx` with embedded normalization, verifies ORT parity, and writes `bot_manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.onnx"
    manifest_path = out_dir / "bot_manifest.json"
    data_sidecar = out_dir / "model.onnx.data"
    if data_sidecar.exists():
        data_sidecar.unlink()

    wrapper = PolicyExportWrapper(model).eval().cpu()
    dummy_obs = torch.zeros((2, spec.obs_dim), dtype=torch.float32)

    output_names: list[str] = []
    dynamic_axes: dict[str, dict[int, str]] = {"obs": {0: "batch"}}
    if spec.total_discrete_logits > 0:
        output_names.append("logits")
        dynamic_axes["logits"] = {0: "batch"}
    if spec.continuous_dim > 0:
        output_names.extend(["mean", "log_std"])
        dynamic_axes["mean"] = {0: "batch"}
        dynamic_axes["log_std"] = {0: "batch"}

    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        model_path.as_posix(),
        input_names=["obs"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=18,
        dynamo=False,
    )

    # Ensure single self-contained ONNX file without external `.onnx.data` sidecar
    onnx_model = onnx.load_model(model_path.as_posix(), load_external_data=True)
    onnx.save_model(onnx_model, model_path.as_posix(), save_as_external_data=False)
    if data_sidecar.exists():
        data_sidecar.unlink()

    # Automated PyTorch vs ONNX Runtime parity check across dynamic batch sizes
    sess = ort.InferenceSession(model_path.as_posix(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for batch in (1, 17):
        x = rng.normal(0.0, 1.0, size=(batch, spec.obs_dim)).astype(np.float32)
        with torch.no_grad():
            pt_raw = wrapper(torch.from_numpy(x))
        pt_outputs = (pt_raw,) if isinstance(pt_raw, torch.Tensor) else pt_raw
        ort_outputs = sess.run(output_names, {"obs": x})
        for name, pt_t, ort_arr in zip(output_names, pt_outputs, ort_outputs, strict=True):
            pt_np = pt_t.detach().cpu().numpy()
            if not np.allclose(pt_np, ort_arr, atol=1e-5, rtol=1e-5):
                max_diff = float(np.max(np.abs(pt_np - ort_arr)))
                raise AssertionError(
                    f"PyTorch vs ONNX parity failed on '{name}' (batch={batch}): max_diff={max_diff}"
                )

    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = BotManifest(
        schema_version=CURRENT_SCHEMA_VERSION,
        model_file="model.onnx",
        model_sha256=sha256,
        spec=spec,
        metadata=metadata or {},
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path
