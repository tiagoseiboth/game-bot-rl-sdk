"""Command-line entrypoint `gamebot-train` for training bots via `bot-bridge` and exporting ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from gamebot_train.bridge import ExternalBridgeEnv, VectorizedBridgeEnv
from gamebot_train.export import export_policy_to_onnx
from gamebot_train.ppo import PPOConfig, VecEnvProtocol, train_ppo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a generic game bot policy with PPO and export ONNX.")
    parser.add_argument(
        "--worker-cmd",
        default=None,
        help="Command to launch a headless bridge worker (required unless --connect-port is set).",
    )
    parser.add_argument(
        "--visual-worker-cmd",
        default=None,
        help="Optional command for worker 0 (e.g. a live interactive C++ window).",
    )
    parser.add_argument(
        "--connect-host",
        default="127.0.0.1",
        help="TCP host of an already-running external engine bridge.",
    )
    parser.add_argument(
        "--connect-port",
        type=int,
        default=None,
        help="TCP port of an already-running external engine bridge (skips spawning workers).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel game workers.")
    parser.add_argument("--total-steps", type=int, default=50_000, help="Total multi-agent env steps.")
    parser.add_argument("--rollout-steps", type=int, default=128, help="Rollout horizon per update.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy regularization coefficient.")
    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=[64, 64],
        help="Hidden layer widths for actor/critic MLPs.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--self-play", action="store_true", help="Retain periodic self-play checkpoints.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for model.onnx and bot_manifest.json.")
    args = parser.parse_args(argv)
    if args.connect_port is None and not args.worker_cmd:
        parser.error("either --worker-cmd or --connect-port must be provided")
    return args


def _build_env(args: argparse.Namespace) -> ExternalBridgeEnv | VectorizedBridgeEnv:
    if args.connect_port is not None:
        return ExternalBridgeEnv(host=args.connect_host, port=args.connect_port, base_seed=args.seed)
    return VectorizedBridgeEnv(
        args.worker_cmd,
        num_workers=args.workers,
        base_seed=args.seed,
        visual_worker_cmd=args.visual_worker_cmd,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with _build_env(args) as env:
        vec_env: VecEnvProtocol = env
        cfg = PPOConfig(
            total_steps=args.total_steps,
            rollout_steps=args.rollout_steps,
            learning_rate=args.lr,
            ent_coef=args.ent_coef,
            hidden_sizes=tuple(args.hidden_sizes),
            seed=args.seed,
            self_play=args.self_play,
        )
        result = train_ppo(vec_env, cfg)
        manifest_path = export_policy_to_onnx(
            result.model,
            env.spec,
            args.out_dir,
            metadata={
                "algorithm": "PPO",
                "total_steps": result.history[-1].env_steps if result.history else 0,
                "final_mean_step_reward": result.history[-1].mean_step_reward if result.history else 0.0,
                "self_play": bool(args.self_play),
            },
        )
        if result.history:
            first = result.history[0]
            last = result.history[-1]
            print(
                f"Training complete: steps={last.env_steps} "
                f"reward={first.mean_step_reward:.4f} -> {last.mean_step_reward:.4f} "
                f"manifest={manifest_path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
