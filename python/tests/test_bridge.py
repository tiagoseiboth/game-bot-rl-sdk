"""Tests for the Python TCP loopback bridge client and vectorized worker wrapper."""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from gamebot_train.bridge import (
    PROTOCOL_VERSION,
    BridgeClient,
    BridgeError,
    VectorizedBridgeEnv,
)


def _write_frame(sock: socket.socket, tag: int, payload: bytes = b"") -> None:
    body = bytes([tag]) + payload
    sock.sendall(struct.pack("<I", len(body)) + body)


def _read_frame(sock: socket.socket) -> tuple[int, bytes]:
    raw_len = sock.recv(4)
    while len(raw_len) < 4:
        chunk = sock.recv(4 - len(raw_len))
        if not chunk:
            raise EOFError("closed")
        raw_len += chunk
    (length,) = struct.unpack("<I", raw_len)
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise EOFError("closed")
        data.extend(chunk)
    return data[0], bytes(data[1:])


def test_bridge_client_handshake_reset_step_close_and_version_error() -> None:
    spec_dict = {
        "obs_dim": 2,
        "action_spec": {"kind": "Discrete", "n": 3},
        "action_labels": ["a", "b", "c"],
        "default_safe_action": {"discrete": [0], "continuous": []},
    }
    spec_bytes = json.dumps(spec_dict).encode("utf-8")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    def server_loop() -> None:
        conn, _ = srv.accept()
        with conn:
            while True:
                try:
                    tag, payload = _read_frame(conn)
                except EOFError:
                    break
                if tag == 0x01:
                    (ver,) = struct.unpack("<I", payload)
                    if ver != PROTOCOL_VERSION:
                        msg = b"protocol mismatch"
                        _write_frame(conn, 0xFF, struct.pack("<I", len(msg)) + msg)
                    else:
                        _write_frame(
                            conn,
                            0x02,
                            struct.pack("<II", PROTOCOL_VERSION, len(spec_bytes)) + spec_bytes,
                        )
                elif tag == 0x03:
                    (seed,) = struct.unpack("<Q", payload)
                    body = (
                        struct.pack("<III", 2, 2, 3)
                        + struct.pack("<QQ", 1, 2)
                        + struct.pack("<ffff", float(seed), 0.0, float(seed), 1.0)
                        + bytes([1, 1, 1, 1, 0, 1])
                        + struct.pack("<ff", 0.0, 0.0)
                        + bytes([0, 0, 0, 0])
                    )
                    _write_frame(conn, 0x04, body)
                elif tag == 0x05:
                    n, branches, cont_dim, d_len, c_len = struct.unpack("<IIIII", payload[:20])
                    assert (n, branches, cont_dim, d_len, c_len) == (2, 1, 0, 2, 0)
                    d_acts = struct.unpack("<ii", payload[20:28])
                    body = (
                        struct.pack("<III", 2, 2, 3)
                        + struct.pack("<QQ", 1, 2)
                        + struct.pack("<ffff", 1.0, 2.0, 3.0, 4.0)
                        + bytes([1, 1, 1, 1, 1, 1])
                        + struct.pack("<ff", float(d_acts[0]), float(d_acts[1]))
                        + bytes([0, 0, 0, 0])
                    )
                    _write_frame(conn, 0x04, body)
                elif tag == 0x06:
                    _write_frame(conn, 0x07)
                    break

    t = threading.Thread(target=server_loop, daemon=True)
    t.start()

    with BridgeClient("127.0.0.1", port) as client:
        spec = client.handshake()
        assert spec.obs_dim == 2
        snap0 = client.reset(7)
        assert snap0.obs.shape == (2, 2)
        assert snap0.masks.shape == (2, 3)
        assert snap0.obs[0, 0] == pytest.approx(7.0)
        snap1 = client.step(np.array([[2], [1]], dtype=np.int32), np.zeros((2, 0), dtype=np.float32))
        assert np.allclose(snap1.rewards, np.array([2.0, 1.0], dtype=np.float32))

    # Version mismatch test
    srv2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv2.bind(("127.0.0.1", 0))
    srv2.listen(1)
    port2 = srv2.getsockname()[1]

    def bad_server() -> None:
        conn, _ = srv2.accept()
        with conn:
            _read_frame(conn)
            msg = b"protocol mismatch"
            _write_frame(conn, 0xFF, struct.pack("<I", len(msg)) + msg)

    t2 = threading.Thread(target=bad_server, daemon=True)
    t2.start()
    with BridgeClient("127.0.0.1", port2) as bad_client:
        with pytest.raises(BridgeError):
            bad_client.handshake()
    srv.close()
    srv2.close()


def test_vectorized_bridge_env_spawns_and_batches_workers(tmp_path: Path) -> None:
    worker_script = tmp_path / "mock_worker.py"
    worker_script.write_text(
        """
import json, socket, struct, sys

spec = {
    "obs_dim": 2,
    "action_spec": {"kind": "Discrete", "n": 2},
    "action_labels": ["a", "b"],
    "default_safe_action": {"discrete": [0], "continuous": []},
}
spec_bytes = json.dumps(spec).encode("utf-8")

def w(conn, tag, payload=b""):
    body = bytes([tag]) + payload
    conn.sendall(struct.pack("<I", len(body)) + body)

def r(conn):
    raw = conn.recv(4)
    while len(raw) < 4:
        c = conn.recv(4 - len(raw))
        if not c: raise EOFError()
        raw += c
    (ln,) = struct.unpack("<I", raw)
    buf = bytearray()
    while len(buf) < ln:
        c = conn.recv(ln - len(buf))
        if not c: raise EOFError()
        buf.extend(c)
    return buf[0], bytes(buf[1:])

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.bind(("127.0.0.1", 0))
srv.listen(1)
print(f"READY {srv.getsockname()[1]}", flush=True)
conn, _ = srv.accept()
step_idx = 0
with conn:
    while True:
        tag, payload = r(conn)
        if tag == 0x01:
            w(conn, 0x02, struct.pack("<II", 1, len(spec_bytes)) + spec_bytes)
        elif tag == 0x03:
            step_idx = 0
            body = struct.pack("<III", 2, 2, 2) + struct.pack("<QQ", 1, 2) + struct.pack("<ffff", 0.0, 0.0, 1.0, 0.0) + bytes([1,1,1,1]) + struct.pack("<ff", 0.0, 0.0) + bytes([0,0,0,0])
            w(conn, 0x04, body)
        elif tag == 0x05:
            step_idx += 1
            done = 1 if step_idx >= 2 else 0
            body = struct.pack("<III", 2, 2, 2) + struct.pack("<QQ", 1, 2) + struct.pack("<ffff", float(step_idx), 0.0, float(step_idx), 1.0) + bytes([1,1,1,1]) + struct.pack("<ff", 1.0, 2.0) + bytes([done, done, 0, 0])
            w(conn, 0x04, body)
        elif tag == 0x06:
            w(conn, 0x07)
            break
""",
        encoding="utf-8",
    )

    cmd = [sys.executable, str(worker_script)]
    with VectorizedBridgeEnv(cmd, num_workers=2, base_seed=10) as vec:
        assert vec.num_envs == 2
        assert vec.agents_per_env == 2
        assert vec.total_agents == 4
        batch0 = vec.reset()
        assert batch0.obs.shape == (4, 2)
        assert batch0.masks.shape == (4, 2)

        batch1 = vec.step(np.zeros((4, 1), dtype=np.int32), np.zeros((4, 0), dtype=np.float32))
        assert batch1.rewards.shape == (4,)
        assert np.all(batch1.terminated == 0)

        # Second step terminates and auto-resets workers transparently
        batch2 = vec.step(np.zeros((4, 1), dtype=np.int32), np.zeros((4, 0), dtype=np.float32))
        assert np.all(batch2.terminated == 1)
        assert np.all(batch2.rewards == np.array([1.0, 2.0, 1.0, 2.0], dtype=np.float32))
