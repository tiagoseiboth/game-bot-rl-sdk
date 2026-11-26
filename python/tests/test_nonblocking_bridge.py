"""Integration tests for NonBlockingBridgeServer, ExternalBridgeEnv, and visual_worker_cmd."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from gamebot_train.bridge import ExternalBridgeEnv, VectorizedBridgeEnv
from gamebot_train.cli import parse_args
from gamebot_train.ppo import PPOConfig, train_ppo

REPO_ROOT = Path(__file__).resolve().parents[2]
HADES_EXE = REPO_ROOT / "target" / "hades_bench" / "hades_bench.exe"


def _spawn_nonblocking_hades() -> tuple[subprocess.Popen[str], int]:
    proc = subprocess.Popen(
        [str(HADES_EXE), "--mode", "bridge-nonblocking", "--port", "0", "--steps-per-frame", "8"],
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
    assert port is not None and port > 0, "Failed to receive READY <port> from non-blocking bridge"
    return proc, port


def test_cli_accepts_connect_port_and_visual_worker() -> None:
    args = parse_args(
        [
            "--connect-host",
            "127.0.0.1",
            "--connect-port",
            "9876",
            "--out-dir",
            "tmp_out",
        ]
    )
    assert args.connect_port == 9876
    assert args.worker_cmd is None

    args_vis = parse_args(
        [
            "--worker-cmd",
            "echo headless",
            "--visual-worker-cmd",
            "echo visual",
            "--workers",
            "2",
            "--out-dir",
            "tmp_out",
        ]
    )
    assert args_vis.visual_worker_cmd == "echo visual"

    with pytest.raises(SystemExit):
        parse_args(["--out-dir", "tmp_out"])


@pytest.mark.skipif(not HADES_EXE.exists(), reason="hades_bench.exe must be compiled before running bridge integration test")
def test_external_bridge_env_trains_on_nonblocking_cpp_server() -> None:
    proc, port = _spawn_nonblocking_hades()
    try:
        with ExternalBridgeEnv(host="127.0.0.1", port=port, base_seed=11) as env:
            assert env.spec.obs_dim == 48
            assert env.total_agents == 1
            cfg = PPOConfig(
                total_steps=64,
                rollout_steps=16,
                num_minibatches=2,
                update_epochs=2,
                hidden_sizes=(32, 32),
                seed=3,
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


def test_vectorized_bridge_uses_visual_worker_cmd_for_slot_zero(tmp_path: Path) -> None:
    mock_worker = tmp_path / "mock_worker.py"
    marker_file = tmp_path / "worker_roles.txt"
    mock_worker.write_text(
        textwrap.dedent(
            """
            import json
            import os
            import socket
            import struct
            import sys
            from pathlib import Path

            role = sys.argv[1]
            marker = Path(sys.argv[2])
            with marker.open("a", encoding="utf-8") as fh:
                fh.write(f"{role}\\n")

            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            print(f"READY {port}", flush=True)
            conn, _ = srv.accept()

            def read_frame():
                hdr = conn.recv(4)
                if len(hdr) < 4:
                    return None, b""
                blen = struct.unpack("<I", hdr)[0]
                buf = b""
                while len(buf) < blen:
                    chunk = conn.recv(blen - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                return buf[0], buf[1:]

            def write_frame(tag, payload=b""):
                body = bytes([tag]) + payload
                conn.sendall(struct.pack("<I", len(body)) + body)

            spec = json.dumps({
                "obs_dim": 4,
                "action_spec": {"kind": "Discrete", "n": 2},
                "action_labels": ["a0", "a1"],
                "default_safe_action": {"discrete": [0], "continuous": []},
            }).encode("utf-8")

            def send_snap(val):
                payload = struct.pack("<III", 1, 4, 2) + struct.pack("<Q", 0)
                payload += struct.pack("<4f", val, 0.0, 0.0, 0.0)
                payload += bytes([1, 1]) + struct.pack("<f", 0.5) + bytes([0, 0])
                write_frame(0x04, payload)

            while True:
                tag, _ = read_frame()
                if tag is None or tag == 0x06:
                    write_frame(0x07)
                    break
                if tag == 0x01:
                    write_frame(0x02, struct.pack("<II", 1, len(spec)) + spec)
                elif tag == 0x03:
                    send_snap(1.0)
                elif tag == 0x05:
                    send_snap(2.0)

            conn.close()
            srv.close()
            """
        ).strip(),
        encoding="utf-8",
    )

    py_exe = sys.executable
    headless_cmd = [py_exe, str(mock_worker), "headless", str(marker_file)]
    visual_cmd = [py_exe, str(mock_worker), "visual", str(marker_file)]
    os.environ.pop("PYTEST_CURRENT_TEST", None)

    with VectorizedBridgeEnv(
        headless_cmd,
        num_workers=2,
        base_seed=5,
        visual_worker_cmd=visual_cmd,
    ) as env:
        batch = env.reset()
        assert batch.obs.shape == (2, 4)
        stepped = env.step(np.array([[0], [1]], dtype=np.int32), np.zeros((2, 0), dtype=np.float32))
        assert stepped.obs.shape == (2, 4)

    roles = marker_file.read_text(encoding="utf-8").splitlines()
    assert sorted(roles) == ["headless", "visual"]
