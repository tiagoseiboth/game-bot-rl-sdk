"""Binary TCP loopback client and vectorized worker manager matching Rust `bot-bridge`."""

from __future__ import annotations

import contextlib
import shlex
import socket
import struct
import subprocess
import time
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from gamebot_train.spec import BotSpec

PROTOCOL_VERSION = 1

_TAG_HANDSHAKE_REQ = 0x01
_TAG_HANDSHAKE_RESP = 0x02
_TAG_RESET_REQ = 0x03
_TAG_STEP_RESP = 0x04
_TAG_STEP_REQ = 0x05
_TAG_CLOSE_REQ = 0x06
_TAG_CLOSE_ACK = 0x07
_TAG_ERROR_RESP = 0xFF


class BridgeError(RuntimeError):
    """Raised on bridge protocol mismatch, malformed frames, or server errors."""


@dataclass
class StepBatch:
    agent_ids: npt.NDArray[np.uint64]
    obs: npt.NDArray[np.float32]
    masks: npt.NDArray[np.uint8]
    rewards: npt.NDArray[np.float32]
    terminated: npt.NDArray[np.uint8]
    truncated: npt.NDArray[np.uint8]


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise BridgeError("unexpected EOF from bridge worker")
        buf.extend(chunk)
    return bytes(buf)


def _write_frame(sock: socket.socket, tag: int, payload: bytes = b"") -> None:
    body = bytes([tag]) + payload
    sock.sendall(struct.pack("<I", len(body)) + body)


def _read_frame(sock: socket.socket) -> tuple[int, bytes]:
    (length,) = struct.unpack("<I", _recv_exact(sock, 4))
    if length == 0:
        raise BridgeError("received empty bridge frame")
    raw = _recv_exact(sock, length)
    tag = raw[0]
    payload = raw[1:]
    if tag == _TAG_ERROR_RESP:
        (msg_len,) = struct.unpack("<I", payload[:4])
        msg = payload[4 : 4 + msg_len].decode("utf-8", errors="replace")
        raise BridgeError(f"bridge server error: {msg}")
    return tag, payload


class BridgeClient:
    """Synchronous TCP client speaking the `bot-bridge` binary wire protocol."""

    def __init__(self, host: str, port: int, timeout_s: float = 15.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._closed = False
        self.spec: BotSpec | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def handshake(self) -> BotSpec:
        _write_frame(self._sock, _TAG_HANDSHAKE_REQ, struct.pack("<I", PROTOCOL_VERSION))
        tag, payload = _read_frame(self._sock)
        if tag != _TAG_HANDSHAKE_RESP:
            raise BridgeError(f"expected HandshakeResp (0x02), got 0x{tag:02x}")
        proto_ver, spec_len = struct.unpack("<II", payload[:8])
        if proto_ver != PROTOCOL_VERSION:
            raise BridgeError(
                f"protocol version mismatch: client={PROTOCOL_VERSION}, server={proto_ver}"
            )
        spec_json = payload[8 : 8 + spec_len].decode("utf-8")
        self.spec = BotSpec.model_validate_json(spec_json)
        return self.spec

    def _decode_step_resp(self, tag: int, payload: bytes) -> StepBatch:
        if tag != _TAG_STEP_RESP:
            raise BridgeError(f"expected StepResp (0x04), got 0x{tag:02x}")
        n_agents, obs_dim, mask_size = struct.unpack("<III", payload[:12])
        offset = 12

        ids_bytes = n_agents * 8
        agent_ids = np.frombuffer(
            payload, dtype="<u8", count=n_agents, offset=offset
        ).astype(np.uint64, copy=True)
        offset += ids_bytes

        obs_count = n_agents * obs_dim
        obs = (
            np.frombuffer(payload, dtype="<f4", count=obs_count, offset=offset)
            .astype(np.float32, copy=True)
            .reshape((n_agents, obs_dim))
        )
        offset += obs_count * 4

        mask_count = n_agents * mask_size
        masks = (
            np.frombuffer(payload, dtype=np.uint8, count=mask_count, offset=offset)
            .copy()
            .reshape((n_agents, mask_size))
        )
        offset += mask_count

        rewards = np.frombuffer(
            payload, dtype="<f4", count=n_agents, offset=offset
        ).astype(np.float32, copy=True)
        offset += n_agents * 4

        terminated = np.frombuffer(
            payload, dtype=np.uint8, count=n_agents, offset=offset
        ).copy()
        offset += n_agents

        truncated = np.frombuffer(
            payload, dtype=np.uint8, count=n_agents, offset=offset
        ).copy()
        return StepBatch(
            agent_ids=agent_ids,
            obs=obs,
            masks=masks,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
        )

    def reset(self, seed: int) -> StepBatch:
        _write_frame(self._sock, _TAG_RESET_REQ, struct.pack("<Q", seed))
        tag, payload = _read_frame(self._sock)
        return self._decode_step_resp(tag, payload)

    def step(
        self,
        discrete: npt.NDArray[np.int32],
        continuous: npt.NDArray[np.float32],
    ) -> StepBatch:
        if self.spec is None:
            raise BridgeError("handshake must succeed before step")
        n_agents = int(discrete.shape[0] if discrete.ndim > 0 else continuous.shape[0])
        branches = self.spec.num_discrete_branches
        cont_dim = self.spec.continuous_dim

        d_flat = np.ascontiguousarray(discrete, dtype="<i4").reshape(-1)
        c_flat = np.ascontiguousarray(continuous, dtype="<f4").reshape(-1)

        header = struct.pack(
            "<IIIII", n_agents, branches, cont_dim, int(d_flat.size), int(c_flat.size)
        )
        _write_frame(self._sock, _TAG_STEP_REQ, header + d_flat.tobytes() + c_flat.tobytes())
        tag, payload = _read_frame(self._sock)
        return self._decode_step_resp(tag, payload)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _write_frame(self._sock, _TAG_CLOSE_REQ)
            _read_frame(self._sock)
        except (OSError, BridgeError):
            pass
        finally:
            self._sock.close()


class SubprocessBridgeWorker:
    """Spawns a game worker printing `READY <port>` and manages its TCP client."""

    def __init__(self, cmd: list[str], startup_timeout_s: float = 15.0) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.proc.stdout is None:
            raise BridgeError("worker stdout pipe missing")

        deadline = time.monotonic() + startup_timeout_s
        port: int | None = None
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    stderr = self.proc.stderr.read() if self.proc.stderr else ""
                    raise BridgeError(
                        f"worker exited early ({self.proc.returncode}): {stderr.strip()}"
                    )
                continue
            stripped = line.strip()
            if stripped.startswith("READY "):
                port = int(stripped.split()[1])
                break
        if port is None:
            self.close()
            raise BridgeError("timed out waiting for worker READY <port>")

        self.client = BridgeClient("127.0.0.1", port)
        self.spec = self.client.handshake()

    def close(self) -> None:
        with contextlib.suppress(OSError, BridgeError):
            self.client.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)


class VectorizedBridgeEnv:
    """Runs N headless game worker processes in parallel and batches multi-agent tensors."""

    def __init__(
        self,
        worker_cmd: str | list[str],
        num_workers: int = 4,
        base_seed: int = 0,
        visual_worker_cmd: str | list[str] | None = None,
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be > 0")
        cmd = shlex.split(worker_cmd, posix=False) if isinstance(worker_cmd, str) else list(worker_cmd)
        visual_cmd = (
            shlex.split(visual_worker_cmd, posix=False)
            if isinstance(visual_worker_cmd, str)
            else (list(visual_worker_cmd) if visual_worker_cmd is not None else None)
        )
        self.workers: list[SubprocessBridgeWorker] = []
        try:
            for idx in range(num_workers):
                chosen_cmd = visual_cmd if (idx == 0 and visual_cmd is not None) else cmd
                self.workers.append(SubprocessBridgeWorker(chosen_cmd))
        except Exception:
            self.close()
            raise

        self.num_envs = num_workers
        self.base_seed = base_seed
        self._episode_counter = 0
        self.spec = self.workers[0].spec
        for w in self.workers[1:]:
            if w.spec != self.spec:
                self.close()
                raise BridgeError("worker BotSpec mismatch across vectorized workers")

        probe = self.reset()
        self.agents_per_env = int(probe.obs.shape[0] // self.num_envs)
        self.total_agents = int(probe.obs.shape[0])

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> StepBatch:
        batches: list[StepBatch] = []
        for idx, worker in enumerate(self.workers):
            self._episode_counter += 1
            batches.append(worker.client.reset(self.base_seed + idx + self._episode_counter * 97))
        return self._concat(batches)

    def step(
        self,
        discrete: npt.NDArray[np.int32],
        continuous: npt.NDArray[np.float32],
    ) -> StepBatch:
        n = self.agents_per_env
        batches: list[StepBatch] = []
        for idx, worker in enumerate(self.workers):
            s = slice(idx * n, (idx + 1) * n)
            snap = worker.client.step(discrete[s], continuous[s])
            # Auto-reset finished workers while preserving exact step rewards & done flags
            if np.all((snap.terminated | snap.truncated) != 0):
                self._episode_counter += 1
                next_snap = worker.client.reset(self.base_seed + idx + self._episode_counter * 97)
                snap = StepBatch(
                    agent_ids=next_snap.agent_ids,
                    obs=next_snap.obs,
                    masks=next_snap.masks,
                    rewards=snap.rewards,
                    terminated=snap.terminated,
                    truncated=snap.truncated,
                )
            batches.append(snap)
        return self._concat(batches)

    @staticmethod
    def _concat(batches: list[StepBatch]) -> StepBatch:
        return StepBatch(
            agent_ids=np.concatenate([b.agent_ids for b in batches], axis=0),
            obs=np.concatenate([b.obs for b in batches], axis=0),
            masks=np.concatenate([b.masks for b in batches], axis=0),
            rewards=np.concatenate([b.rewards for b in batches], axis=0),
            terminated=np.concatenate([b.terminated for b in batches], axis=0),
            truncated=np.concatenate([b.truncated for b in batches], axis=0),
        )

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self.workers.clear()


class ExternalBridgeEnv:
    """Attaches directly to an already-running external game engine / GUI TCP bridge."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        base_seed: int = 0,
    ) -> None:
        if port <= 0:
            raise ValueError("port must be > 0")
        self.host = host
        self.port = port
        self.base_seed = base_seed
        self._episode_counter = 0
        self.client = BridgeClient(host, port)
        self.spec = self.client.handshake()
        probe = self.reset()
        self.agents_per_env = int(probe.obs.shape[0])
        self.total_agents = int(probe.obs.shape[0])

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> StepBatch:
        self._episode_counter += 1
        return self.client.reset(self.base_seed + self._episode_counter * 97)

    def step(
        self,
        discrete: npt.NDArray[np.int32],
        continuous: npt.NDArray[np.float32],
    ) -> StepBatch:
        snap = self.client.step(discrete, continuous)
        if np.all((snap.terminated | snap.truncated) != 0):
            self._episode_counter += 1
            next_snap = self.client.reset(self.base_seed + self._episode_counter * 97)
            snap = StepBatch(
                agent_ids=next_snap.agent_ids,
                obs=next_snap.obs,
                masks=next_snap.masks,
                rewards=snap.rewards,
                terminated=snap.terminated,
                truncated=snap.truncated,
            )
        return snap

    def close(self) -> None:
        with contextlib.suppress(OSError, BridgeError):
            self.client.close()
