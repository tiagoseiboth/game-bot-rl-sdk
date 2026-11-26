"""Tests for the Decision Tree Inspector UI local HTTP server and log discovery."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.decision_inspector_ui.server import create_server, discover_logs, load_log_payload


def _write_sample_jsonl(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(count):
        lines.append(
            json.dumps(
                {
                    "tick": i,
                    "agent_id": 0,
                    "backend_used": "Cpu",
                    "latency_us": 15,
                    "policy_mode": "Greedy",
                    "reason": "GreedyMaxProb",
                    "discrete_branches": [
                        {
                            "branch_index": 0,
                            "chosen_action": 0,
                            "chosen_label": "attack",
                            "chosen_prob": 0.85,
                            "entropy": 0.42,
                            "top_k": [{"action": 0, "label": "attack", "prob": 0.85}],
                            "probs": [0.85, 0.15],
                            "action_mask": [1, 1],
                        }
                    ],
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_discover_and_load_logs_prevents_path_traversal(tmp_path: Path) -> None:
    _write_sample_jsonl(tmp_path / "hades_bench" / "build_decisions.jsonl", 3)
    _write_sample_jsonl(tmp_path / "arena_2d" / "decisions.jsonl", 2)

    logs = discover_logs(tmp_path)
    assert len(logs) == 2
    assert logs[0]["id"] == "hades_bench/build_decisions.jsonl"
    assert logs[0]["decisions_count"] == 3

    payload = load_log_payload(tmp_path, "arena_2d/decisions.jsonl")
    assert payload["stats"]["total"] == 2
    assert payload["stats"]["avg_entropy"] == pytest.approx(0.42)

    with pytest.raises(PermissionError):
        load_log_payload(tmp_path, "../secret.jsonl")


def test_http_api_serves_logs_and_blocks_traversal(tmp_path: Path) -> None:
    _write_sample_jsonl(tmp_path / "tactical_turn" / "decisions.jsonl", 4)
    server = create_server("127.0.0.1", 0, tmp_path)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/logs") as resp:
            logs_data = json.loads(resp.read().decode("utf-8"))
        assert len(logs_data["logs"]) == 1

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/log?id=tactical_turn/decisions.jsonl"
        ) as resp:
            log_data = json.loads(resp.read().decode("utf-8"))
        assert log_data["stats"]["total"] == 4

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/log?id=../evil.jsonl")
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
