"""Reproducible deterministic and stochastic MAPF policy evaluation."""

import numpy as np
import torch

from lifelong_mapf.envs import VectorizedMAPFEnv


@torch.no_grad()
def evaluate_policy(
    env: VectorizedMAPFEnv,
    policy: torch.nn.Module,
    episodes: int,
    seed: int,
    device: torch.device | str,
    *,
    deterministic: bool = True,
    action_seed: int | None = None,
) -> dict[str, float]:
    """Evaluate one policy mode on a reproducible fixed sequence of maps.

    When ``deterministic`` is false, ``action_seed`` fixes the categorical action
    samples without advancing the training RNG state.  This makes the stochastic
    evaluation directly comparable across checkpoints and runs.
    """
    if env.num_envs != 1:
        raise ValueError("evaluation requires an environment with num_envs=1")
    device, episodes = torch.device(device), int(episodes)
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not deterministic and action_seed is None:
        raise ValueError("stochastic evaluation requires action_seed")
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    was_training = policy.training
    with torch.random.fork_rng(devices=cuda_devices):
        if not deterministic:
            torch.manual_seed(int(action_seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(action_seed))
        policy.eval()
        reset = env.reset(seed=seed)
        obs, mask, features = reset.obs, reset.action_mask, reset.global_features
        returns, lengths, final_distances, successes, goals_completed = (
            [],
            [],
            [],
            0,
            [],
        )
        episode_return, episode_length, episode_goals_completed = 0.0, 0, 0
        while len(returns) < episodes:
            feature_tensors = {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in features.items()}
            actions = policy.act(
                torch.as_tensor(obs, dtype=torch.float32, device=device),
                torch.as_tensor(mask, dtype=torch.bool, device=device),
                feature_tensors,
                deterministic=deterministic,
            ).actions.cpu().numpy()
            step = env.step(actions)
            episode_return += float(step.reward[0]); episode_length += 1
            episode_goals_completed += int(step.info["goals_completed"][0])
            if bool(step.terminated[0] or step.truncated[0]):
                returns.append(episode_return); lengths.append(episode_length)
                final_distances.append(float(step.info["mean_distance_to_goal"][0]))
                goals_completed.append(episode_goals_completed)
                successes += int(step.terminated[0])
                episode_return, episode_length, episode_goals_completed = 0.0, 0, 0
                reset = env.reset(indices=[0])
                obs, mask, features = reset.obs, reset.action_mask, reset.global_features
            else:
                obs, mask, features = step.obs, step.action_mask, step.global_features
    if was_training:
        policy.train()
    metrics = {
        "eval_mean_episode_return": float(np.mean(returns)),
        "eval_mean_final_distance_to_goal": float(
            np.mean(final_distances)
        ),
    }
    if env.task_mode == "lifelong":
        metrics.update(
            **{
                "eval_mean_goals_completed_per_episode": float(
                    np.mean(goals_completed)
                ),
                "eval_goal_completion_throughput": float(
                    sum(goals_completed) / (env.num_agents * sum(lengths))
                ),
            }
        )
    else:
        metrics["eval_success_rate"] = float(successes / episodes)
    return metrics
