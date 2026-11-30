"""Local HTTP server and JSONL parser for the BOT Decision Tree Inspector UI."""

from __future__ import annotations

import argparse
import json
import mimetypes
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"

_KNOWN_GAMES: dict[str, tuple[str, str]] = {
    "cs2_bench/interactive_combat.jsonl": (
        "Counter-Strike 2 — Interativo (Combate ao Vivo)",
        "Janela Gráfica Win32 • 2v2 Bombsite A (Humano vs IA)",
    ),
    "cs2_bench/interactive_buy.jsonl": (
        "Counter-Strike 2 — Interativo (Economia & Buy)",
        "Janela Gráfica Win32 • Compras de Armas & Utilitários",
    ),
    "cs2_bench/combat_decisions.jsonl": (
        "Counter-Strike 2 — Combate Tático (2v2)",
        "C++17 Tactical FPS • Ação em Tempo Real (Hybrid)",
    ),
    "cs2_bench/buy_decisions.jsonl": (
        "Counter-Strike 2 — Economia & Buy Rounds",
        "C++17 Tactical FPS • Gestão de Economia (Discrete)",
    ),
    "hades_bench/interactive_combat.jsonl": (
        "Hades Bench — Interativo (Combate ao Vivo)",
        "Janela Gráfica Win32 • Combate Humano vs Bot",
    ),
    "hades_bench/interactive_build.jsonl": (
        "Hades Bench — Interativo (Builds ao Vivo)",
        "Janela Gráfica Win32 • Escolhas de Armas/Bênçãos",
    ),
    "hades_bench/build_decisions.jsonl": (
        "Hades Bench — Build (Armas & Bênçãos)",
        "C++17 Roguelike • Decisão Estratégica (Discrete)",
    ),
    "hades_bench/combat_decisions.jsonl": (
        "Hades Bench — Combate (Tempo Real)",
        "C++17 Roguelike • Ação em Tempo Real (Hybrid)",
    ),
    "arena_2d/decisions.jsonl": (
        "Arena 2D",
        "Rust Tempo Real Multiagente (Hybrid)",
    ),
    "tactical_turn/decisions.jsonl": (
        "Tactical Turn",
        "Rust Tático por Turnos em Grid (Discrete)",
    ),
}


def _classify_log(rel_posix: str) -> tuple[str, str]:
    if rel_posix in _KNOWN_GAMES:
        return _KNOWN_GAMES[rel_posix]
    parts = rel_posix.split("/")
    game = parts[0].replace("_", " ").title() if len(parts) > 1 else "Jogo Customizado"
    return game, rel_posix


def discover_logs(artifacts_root: Path) -> list[dict[str, Any]]:
    """Scans `artifacts_root` for `.jsonl` decision logs and returns metadata cards."""
    root = artifacts_root.resolve()
    if not root.exists():
        return []

    priority = list(_KNOWN_GAMES.keys())
    items: list[dict[str, Any]] = []
    for path in root.rglob("*.jsonl"):
        if not path.is_file():
            continue
        rel_posix = path.relative_to(root).as_posix()
        title, subtitle = _classify_log(rel_posix)
        line_count = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    line_count += 1
        items.append(
            {
                "id": rel_posix,
                "title": title,
                "subtitle": subtitle,
                "rel_path": rel_posix,
                "size_bytes": path.stat().st_size,
                "decisions_count": line_count,
            }
        )

    def sort_key(entry: dict[str, Any]) -> tuple[int, str]:
        rid = str(entry["id"])
        idx = priority.index(rid) if rid in priority else len(priority)
        return (idx, rid)

    items.sort(key=sort_key)
    return items


def compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes aggregate entropy, latency, fallback count, and agent/reason breakdowns."""
    total = len(records)
    entropies: list[float] = []
    latencies: list[float] = []
    reasons: dict[str, int] = {}
    backends: dict[str, int] = {}
    agents: set[int] = set()
    fallbacks = 0

    for rec in records:
        agents.add(int(rec.get("agent_id", 0)))
        lat = rec.get("latency_us")
        if isinstance(lat, (int, float)):
            latencies.append(float(lat))
        backend = str(rec.get("backend_used", "Unknown"))
        backends[backend] = backends.get(backend, 0) + 1

        reason_raw = rec.get("reason", "Unknown")
        if isinstance(reason_raw, dict):
            reason_key = "Fallback:" + str(reason_raw.get("Fallback", "Unknown"))
            fallbacks += 1
        else:
            reason_key = str(reason_raw)
            if reason_key.startswith("Fallback"):
                fallbacks += 1
        reasons[reason_key] = reasons.get(reason_key, 0) + 1

        branches = rec.get("discrete_branches") or []
        if branches and isinstance(branches[0], dict):
            ent = branches[0].get("entropy")
            if isinstance(ent, (int, float)):
                entropies.append(max(0.0, float(ent)))

    return {
        "total": total,
        "avg_entropy": (sum(entropies) / len(entropies)) if entropies else 0.0,
        "avg_latency_us": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "fallback_count": fallbacks,
        "reasons": reasons,
        "backends": backends,
        "agents": sorted(agents),
    }


def load_log_payload(artifacts_root: Path, rel_id: str) -> dict[str, Any]:
    """Loads and validates a JSONL log inside `artifacts_root`, preventing path traversal."""
    if not rel_id or rel_id.startswith(("/", "\\")):
        raise ValueError("invalid log id")
    root = artifacts_root.resolve()
    candidate = (root / rel_id).resolve()
    if not candidate.is_relative_to(root):
        raise PermissionError("path escapes artifacts directory")
    if not candidate.is_file():
        raise FileNotFoundError(f"log not found: {rel_id}")

    records: list[dict[str, Any]] = []
    skipped_lines = 0
    with candidate.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                skipped_lines += 1
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
            else:
                skipped_lines += 1

    rel_posix = candidate.relative_to(root).as_posix()
    title, subtitle = _classify_log(rel_posix)
    stats = compute_stats(records)
    stats["skipped_lines"] = skipped_lines
    return {
        "meta": {
            "id": rel_posix,
            "title": title,
            "subtitle": subtitle,
            "rel_path": rel_posix,
            "size_bytes": candidate.stat().st_size,
        },
        "stats": stats,
        "records": records,
    }


class InspectorRequestHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, artifacts_root: Path, **kwargs: Any) -> None:
        self.artifacts_root = artifacts_root
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, rel_path: str) -> None:
        clean = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
        target = (STATIC_DIR / clean).resolve()
        if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        mime, _ = mimetypes.guess_type(target.name)
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/logs":
            self._send_json(HTTPStatus.OK, {"logs": discover_logs(self.artifacts_root)})
            return
        if parsed.path == "/api/log":
            qs = parse_qs(parsed.query)
            rel_id = (qs.get("id") or [""])[0]
            try:
                payload = load_log_payload(self.artifacts_root, rel_id)
            except PermissionError as err:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(err)})
                return
            except ValueError as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                return
            except FileNotFoundError as err:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(err)})
                return
            self._send_json(HTTPStatus.OK, payload)
            return
        self._send_static(parsed.path)


def create_server(host: str, port: int, artifacts_dir: Path) -> ThreadingHTTPServer:
    handler = partial(InspectorRequestHandler, artifacts_root=artifacts_dir.resolve())
    return ThreadingHTTPServer((host, port), handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the BOT Decision Tree Inspector UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    parser.add_argument("--open", action="store_true", help="Open browser automatically.")
    args = parser.parse_args(argv)

    server = create_server(args.host, args.port, args.artifacts_dir)
    url = f"http://{args.host}:{server.server_port}"
    print(f"Decision Tree Inspector UI serving {args.artifacts_dir.resolve()} at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
