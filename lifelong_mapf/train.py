#!/usr/bin/env python
"""Train MAPF with joint, singleton, or adjacent subset-ratio PPO."""

import argparse
import csv
from pathlib import Path

import torch
import yaml

from lifelong_mapf.algorithms.subset_ratio_ppo.trainer import (
    PPOConfig,
    PPOTrainer,
)
from lifelong_mapf.envs import VectorizedMAPFEnv
from lifelong_mapf.evaluation import evaluate_policy
from lifelong_mapf.policies import build_lifelong_mapf_policy
from lifelong_mapf.utils.reproducibility import configure_reproducibility


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--ppo-epochs", type=int)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument(
        "--disable-kl-early-stopping",
        action="store_true",
    )
    parser.add_argument("--clip-epsilon", type=float)
    parser.add_argument(
        "--partition-family",
        choices=("joint", "singletons", "adjacent_subsets"),
    )
    parser.add_argument("--subset-size", type=int)
    parser.add_argument(
        "--mixture-transfer-weighting",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--value-coef", type=float)
    parser.add_argument(
        "--actor-factorization",
        choices=("autoregressive", "independent"),
    )
    parser.add_argument(
        "--eval-mode",
        choices=("deterministic", "stochastic"),
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda")
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--use-wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-run-name")
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
    )
    parser.add_argument("--wandb-tags", nargs="*")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _apply_overrides(config, args)

    seed = int(config.get("seed", 1))
    configure_reproducibility(
        seed,
        bool(
            config.get("reproducibility", {}).get(
                "deterministic", True
            )
        ),
    )
    device = _resolve_device(args.device or config.get("device", "auto"))

    env = _build_env(config["env"], seed)
    policy = _build_policy(config.get("model", {}), env)
    _compile_policy(policy, config.get("runtime", {}))

    ppo_config = PPOConfig(**config["ppo"])
    trainer = PPOTrainer(env, policy, ppo_config, device)

    eval_config = config.get("eval", {})
    eval_env = None
    if bool(eval_config.get("enabled", False)):
        eval_env = _build_env(
            {
                **config["env"],
                "num_envs": 1,
            },
            int(eval_config.get("seed", seed + 10_000)),
        )

    logging = config.get("logging", {})
    run_name = str(
        logging.get("run_name", config_path.stem)
    )
    run_dir = Path(
        logging.get("output_dir", "lifelong_mapf/runs")
    ) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    wandb_run = _start_wandb(config, run_dir)

    updates = int(config.get("updates", 1))
    rows: list[dict[str, float]] = []
    for update in range(1, updates + 1):
        metrics = trainer.train_iteration()
        metrics.update(
            update=float(update),
            env_steps=float(
                update
                * ppo_config.n_steps
                * env.num_envs
            ),
        )
        if (
            eval_env is not None
            and update % int(eval_config.get("interval", 25)) == 0
        ):
            eval_seed = int(eval_config.get("seed", seed + 10_000))
            eval_mode = str(eval_config.get("mode", "stochastic"))
            metrics.update(
                evaluate_policy(
                    eval_env,
                    policy,
                    episodes=int(eval_config.get("episodes", 32)),
                    seed=eval_seed,
                    device=device,
                    deterministic=eval_mode == "deterministic",
                    action_seed=(
                        None
                        if eval_mode == "deterministic"
                        else int(
                            eval_config.get(
                                "stochastic_action_seed",
                                eval_seed + 10_000,
                            )
                        )
                    ),
                )
            )
            _save_checkpoint(
                run_dir
                / "checkpoints"
                / f"policy_update_{update:06d}.pt",
                policy,
                config,
                update,
                int(metrics["env_steps"]),
            )

        rows.append(metrics)
        _write_metrics(run_dir / "metrics.csv", rows)
        if wandb_run is not None:
            wandb_run.log(
                metrics, step=int(metrics["env_steps"])
            )
        print(
            " ".join(
                f"{key}={value:.4f}"
                for key, value in sorted(metrics.items())
            ),
            flush=True,
        )

    _save_checkpoint(
        run_dir / "policy.pt",
        policy,
        config,
        updates,
        updates * ppo_config.n_steps * env.num_envs,
    )
    if wandb_run is not None:
        wandb_run.finish()
    env.close()
    if eval_env is not None:
        eval_env.close()


def _apply_overrides(
    config: dict,
    args: argparse.Namespace,
) -> None:
    if args.seed is not None:
        config["seed"] = args.seed
    if args.updates is not None:
        config["updates"] = args.updates
    ppo = config.setdefault("ppo", {})
    overrides = {
        "ppo_epochs": args.ppo_epochs,
        "target_kl": args.target_kl,
        "clip_epsilon": args.clip_epsilon,
        "partition_family": args.partition_family,
        "subset_size": args.subset_size,
        "use_mixture_transfer_weighting": (
            args.mixture_transfer_weighting
        ),
        "learning_rate": args.learning_rate,
        "entropy_coef": args.entropy_coef,
        "value_coef": args.value_coef,
    }
    for key, value in overrides.items():
        if value is not None:
            ppo[key] = value
    if args.disable_kl_early_stopping:
        ppo["target_kl"] = None

    if args.actor_factorization is not None:
        config.setdefault("model", {})[
            "actor_factorization"
        ] = args.actor_factorization
    if args.eval_mode is not None:
        config.setdefault("eval", {})["mode"] = args.eval_mode
    if args.output_dir is not None:
        config.setdefault("logging", {})[
            "output_dir"
        ] = args.output_dir
    if args.run_name is not None:
        config.setdefault("logging", {})["run_name"] = args.run_name

    logging = config.setdefault("logging", {})
    wandb_overrides = {
        "use_wandb": args.use_wandb,
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "wandb_group": args.wandb_group,
        "wandb_run_name": args.wandb_run_name,
        "wandb_mode": args.wandb_mode,
        "wandb_tags": args.wandb_tags,
    }
    for key, value in wandb_overrides.items():
        if value is not None:
            logging[key] = value


def _build_env(
    env_config: dict,
    seed: int,
) -> VectorizedMAPFEnv:
    reward = env_config.get("reward", {})
    return VectorizedMAPFEnv(
        num_envs=int(env_config["num_envs"]),
        num_agents=int(env_config["num_agents"]),
        height=int(env_config["height"]),
        width=int(env_config["width"]),
        obstacle_density_range=tuple(
            env_config["obstacle_density_range"]
        ),
        fov_radius=int(env_config["fov_radius"]),
        max_episode_steps=int(env_config["max_episode_steps"]),
        obs_channels=tuple(
            env_config.get(
                "obs_channels",
                ("agents", "obstacles", "cost_to_go"),
            )
        ),
        seed=int(seed),
        reward_distance_coef=float(
            reward.get("distance_coef", 0.0)
        ),
        reward_success_bonus=float(
            reward.get("success_bonus", 0.0)
        ),
        task_mode=str(
            env_config.get("task_mode", "lifelong")
        ),
        reward_goal_completion_bonus=float(
            reward.get("goal_completion_bonus", 1.0)
        ),
    )


def _build_policy(
    model_config: dict,
    env: VectorizedMAPFEnv,
) -> torch.nn.Module:
    return build_lifelong_mapf_policy(
        len(env.obs_channels),
        env.height,
        env.width,
        model_dim=int(model_config.get("model_dim", 96)),
        num_blocks=int(model_config.get("num_blocks", 2)),
        num_heads=int(model_config.get("num_heads", 4)),
        goal_dim=int(model_config.get("goal_dim", 16)),
        local_grid_size=2 * env.fov_radius + 1,
        actor_factorization=str(
            model_config.get(
                "actor_factorization", "independent"
            )
        ),
    )


def _compile_policy(
    policy: torch.nn.Module,
    runtime_config: dict,
) -> None:
    if not bool(runtime_config.get("compile_policy", False)):
        return
    mode = str(
        runtime_config.get("compile_mode", "reduce-overhead")
    )
    # The fixed-shape teacher-forced PPO and critic paths benefit from
    # compilation. Cached autoregressive sampling remains eager.
    policy.evaluate_actions = torch.compile(
        policy.evaluate_actions, mode=mode
    )
    policy.get_values = torch.compile(policy.get_values, mode=mode)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(name)


def _write_metrics(
    path: Path,
    rows: list[dict[str, float]],
) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_checkpoint(
    path: Path,
    policy: torch.nn.Module,
    config: dict,
    update: int,
    env_steps: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "config": config,
            "update": int(update),
            "env_steps": int(env_steps),
        },
        path,
    )


def _start_wandb(config: dict, run_dir: Path):
    logging = config.get("logging", {})
    if not bool(logging.get("use_wandb", False)):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging is enabled but wandb is not installed."
        ) from exc

    ppo = config["ppo"]
    tags = list(logging.get("wandb_tags") or [])
    tags.extend(
        (
            "pipeline:subset_ratio_ppo",
            f"partition:{ppo['partition_family']}",
            "mixture_transfer_weighting:"
            f"{ppo.get('use_mixture_transfer_weighting', False)}",
            "actor_factorization:"
            f"{config.get('model', {}).get('actor_factorization', 'independent')}",
        )
    )
    kwargs = {
        "config": config,
        "project": logging.get(
            "wandb_project",
            "Subset_Ratio_PPO_LMAPF",
        ),
        "entity": logging.get("wandb_entity"),
        "name": (
            logging.get("wandb_run_name")
            or logging.get("run_name")
        ),
        "group": logging.get("wandb_group"),
        "tags": tags,
        "dir": str(run_dir),
        "job_type": "training",
        "reinit": True,
    }
    if logging.get("wandb_mode") is not None:
        kwargs["mode"] = logging["wandb_mode"]
    return wandb.init(**kwargs)


if __name__ == "__main__":
    main()
