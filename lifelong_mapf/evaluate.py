#!/usr/bin/env python
"""Evaluate a saved MAPF policy checkpoint on a fixed map suite."""

import argparse
from pathlib import Path

import torch

from lifelong_mapf.evaluation import evaluate_policy
from lifelong_mapf.envs import VectorizedMAPFEnv
from lifelong_mapf.policies import build_lifelong_mapf_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to policy.pt")
    parser.add_argument("--max-episode-steps", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--mode", choices=("deterministic", "stochastic"), default="deterministic")
    parser.add_argument("--action-seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    device = _resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    env_cfg = config["env"]
    model_cfg = config.get("model", {})
    eval_cfg = config.get("eval", {})
    eval_seed = int(
        args.eval_seed
        if args.eval_seed is not None
        else eval_cfg.get("seed", int(config.get("seed", 1)) + 10_000)
    )
    action_seed = int(
        args.action_seed
        if args.action_seed is not None
        else eval_cfg.get("stochastic_action_seed", eval_seed + 10_000)
    )

    env = VectorizedMAPFEnv(
        num_envs=1,
        num_agents=int(env_cfg["num_agents"]),
        height=int(env_cfg["height"]),
        width=int(env_cfg["width"]),
        obstacle_density_range=tuple(env_cfg["obstacle_density_range"]),
        fov_radius=int(env_cfg["fov_radius"]),
        max_episode_steps=int(args.max_episode_steps),
        obs_channels=tuple(env_cfg.get("obs_channels", ("agents", "obstacles", "cost_to_go"))),
        seed=eval_seed,
        reward_distance_coef=float(env_cfg.get("reward", {}).get("distance_coef", 1.0)),
        reward_success_bonus=float(env_cfg.get("reward", {}).get("success_bonus", 0.0)),
        task_mode=str(env_cfg.get("task_mode", "episodic")),
        reward_goal_completion_bonus=float(env_cfg.get("reward", {}).get("goal_completion_bonus", 0.0)),
    )
    policy = build_lifelong_mapf_policy(
        len(env.obs_channels),
        env.height,
        env.width,
        model_dim=int(model_cfg.get("model_dim", 96)),
        num_blocks=int(model_cfg.get("num_blocks", 2)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        goal_dim=int(model_cfg.get("goal_dim", 16)),
        local_grid_size=2 * env.fov_radius + 1,
        actor_factorization=str(model_cfg.get("actor_factorization", "autoregressive")),
    ).to(device)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    metrics = evaluate_policy(
        env,
        policy,
        episodes=int(args.episodes),
        seed=eval_seed,
        device=device,
        deterministic=args.mode == "deterministic",
        action_seed=None if args.mode == "deterministic" else action_seed,
    )
    print(" ".join(f"{name}={value:.6f}" for name, value in sorted(metrics.items())))
    env.close()


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


if __name__ == "__main__":
    main()
