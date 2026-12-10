#!/usr/bin/env python
"""Render one reproducible checkpoint episode as an animated GIF."""

import argparse
import colorsys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from lifelong_mapf.envs import VectorizedMAPFEnv
from lifelong_mapf.policies import build_lifelong_mapf_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to policy.pt")
    parser.add_argument("--output", help="Output GIF path")
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--episode-seed", type=int)
    parser.add_argument(
        "--mode",
        choices=("deterministic", "stochastic"),
        help="Defaults to the checkpoint evaluation mode",
    )
    parser.add_argument("--action-seed", type=int)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--cell-size", type=int, default=56)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def generate_episode_gif(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    max_episode_steps: int | None = None,
    episode_seed: int | None = None,
    mode: str | None = None,
    action_seed: int | None = None,
    fps: float = 4.0,
    cell_size: int = 56,
    device: str | torch.device = "auto",
) -> dict[str, float | int | str]:
    """Load a policy checkpoint, run one episode, and save its frames."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if cell_size < 24:
        raise ValueError("cell_size must be at least 24 pixels")

    resolved_device = _resolve_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=False,
    )
    config = checkpoint["config"]
    env_config = config["env"]
    model_config = config.get("model", {})
    eval_config = config.get("eval", {})

    horizon = int(
        max_episode_steps
        if max_episode_steps is not None
        else env_config["max_episode_steps"]
    )
    if horizon <= 0:
        raise ValueError("max_episode_steps must be positive")
    episode_seed = int(
        episode_seed
        if episode_seed is not None
        else eval_config.get(
            "seed",
            int(config.get("seed", 1)) + 10_000,
        )
    )
    mode = str(mode or eval_config.get("mode", "deterministic"))
    if mode not in {"deterministic", "stochastic"}:
        raise ValueError("mode must be 'deterministic' or 'stochastic'")
    action_seed = int(
        action_seed
        if action_seed is not None
        else eval_config.get(
            "stochastic_action_seed",
            episode_seed + 10_000,
        )
    )

    env = _build_single_env(env_config, episode_seed, horizon)
    policy = _build_policy(model_config, env).to(resolved_device)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()

    colors = _agent_colors(env.num_agents)
    frames: list[Image.Image] = []
    episode_return = 0.0
    goals_completed = 0
    steps = 0

    cuda_devices = (
        [
            resolved_device.index
            if resolved_device.index is not None
            else torch.cuda.current_device()
        ]
        if resolved_device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            if mode == "stochastic":
                torch.manual_seed(action_seed)
                if resolved_device.type == "cuda":
                    torch.cuda.manual_seed_all(action_seed)

            reset = env.reset(seed=episode_seed)
            obs = reset.obs
            action_mask = reset.action_mask
            global_features = reset.global_features
            frames.append(
                _draw_frame(
                    env,
                    colors,
                    step=0,
                    episode_return=0.0,
                    goals_completed=0,
                    completed_agents=np.zeros(
                        env.num_agents,
                        dtype=bool,
                    ),
                    cell_size=cell_size,
                )
            )

            done = False
            while not done:
                features = {
                    name: torch.as_tensor(
                        value,
                        dtype=torch.float32,
                        device=resolved_device,
                    )
                    for name, value in global_features.items()
                }
                policy_step = policy.act(
                    torch.as_tensor(
                        obs,
                        dtype=torch.float32,
                        device=resolved_device,
                    ),
                    torch.as_tensor(
                        action_mask,
                        dtype=torch.bool,
                        device=resolved_device,
                    ),
                    features,
                    deterministic=mode == "deterministic",
                )

                # Keep the old targets because lifelong goals are replaced
                # inside env.step immediately after an agent reaches one.
                assert env.goal_positions is not None
                old_goals = env.goal_positions[0].copy()
                transition = env.step(
                    policy_step.actions.detach().cpu().numpy()
                )
                assert env.agent_positions is not None
                completed_agents = np.all(
                    env.agent_positions[0] == old_goals,
                    axis=-1,
                )

                steps += 1
                episode_return += float(transition.reward[0])
                goals_completed += int(
                    transition.info["goals_completed"][0]
                )
                frames.append(
                    _draw_frame(
                        env,
                        colors,
                        step=steps,
                        episode_return=episode_return,
                        goals_completed=goals_completed,
                        completed_agents=completed_agents,
                        cell_size=cell_size,
                    )
                )
                done = bool(
                    transition.terminated[0]
                    or transition.truncated[0]
                )
                obs = transition.obs
                action_mask = transition.action_mask
                global_features = transition.global_features
    finally:
        env.close()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_duration_ms = max(1, round(1000.0 / fps))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        disposal=2,
    )
    return {
        "output": str(output_path),
        "episode_steps": steps,
        "episode_return": episode_return,
        "goals_completed": goals_completed,
        "mode": mode,
        "episode_seed": episode_seed,
        "action_seed": action_seed,
    }


def _build_single_env(
    env_config: dict,
    seed: int,
    horizon: int,
) -> VectorizedMAPFEnv:
    reward = env_config.get("reward", {})
    return VectorizedMAPFEnv(
        num_envs=1,
        num_agents=int(env_config["num_agents"]),
        height=int(env_config["height"]),
        width=int(env_config["width"]),
        obstacle_density_range=tuple(
            env_config["obstacle_density_range"]
        ),
        fov_radius=int(env_config["fov_radius"]),
        max_episode_steps=horizon,
        obs_channels=tuple(
            env_config.get(
                "obs_channels",
                ("agents", "obstacles", "cost_to_go"),
            )
        ),
        seed=seed,
        reward_distance_coef=float(
            reward.get("distance_coef", 0.0)
        ),
        reward_success_bonus=float(
            reward.get("success_bonus", 0.0)
        ),
        task_mode=str(env_config.get("task_mode", "lifelong")),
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
                "actor_factorization",
                "independent",
            )
        ),
    )


def _draw_frame(
    env: VectorizedMAPFEnv,
    colors: list[tuple[int, int, int]],
    *,
    step: int,
    episode_return: float,
    goals_completed: int,
    completed_agents: np.ndarray,
    cell_size: int,
) -> Image.Image:
    assert env.obstacle_map is not None
    assert env.agent_positions is not None
    assert env.goal_positions is not None

    header_height = max(48, cell_size)
    canvas = Image.new(
        "RGB",
        (
            env.width * cell_size,
            env.height * cell_size + header_height,
        ),
        (248, 248, 248),
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(max(11, cell_size // 4), bold=True)
    small_font = _font(max(9, cell_size // 5), bold=True)
    draw.text(
        (8, 6),
        (
            f"step {step}/{env.max_episode_steps}   "
            f"return {episode_return:.1f}   "
            f"goals {goals_completed}"
        ),
        fill=(25, 25, 25),
        font=font,
    )

    top = header_height
    for row in range(env.height):
        for col in range(env.width):
            x0, y0 = col * cell_size, top + row * cell_size
            fill = (
                (55, 58, 64)
                if env.obstacle_map[0, row, col]
                else (255, 255, 255)
            )
            draw.rectangle(
                (x0, y0, x0 + cell_size, y0 + cell_size),
                fill=fill,
                outline=(205, 205, 205),
                width=1,
            )

    # A goal is an outlined square carrying the same index and color as its
    # corresponding filled agent circle.
    for index, (row, col) in enumerate(env.goal_positions[0]):
        x0 = int(col) * cell_size
        y0 = top + int(row) * cell_size
        inset = max(3, cell_size // 12)
        draw.rectangle(
            (
                x0 + inset,
                y0 + inset,
                x0 + cell_size - inset,
                y0 + cell_size - inset,
            ),
            outline=colors[index],
            width=max(2, cell_size // 14),
        )
        draw.text(
            (x0 + inset + 2, y0 + inset + 1),
            str(index),
            fill=colors[index],
            font=small_font,
            stroke_width=1,
            stroke_fill=(255, 255, 255),
        )

    for index, (row, col) in enumerate(env.agent_positions[0]):
        x0 = int(col) * cell_size
        y0 = top + int(row) * cell_size
        inset = max(8, cell_size // 5)
        circle = (
            x0 + inset,
            y0 + inset,
            x0 + cell_size - inset,
            y0 + cell_size - inset,
        )
        if completed_agents[index]:
            ring = max(3, cell_size // 15)
            draw.ellipse(
                (
                    circle[0] - ring,
                    circle[1] - ring,
                    circle[2] + ring,
                    circle[3] + ring,
                ),
                fill=(255, 196, 0),
            )
        draw.ellipse(circle, fill=colors[index], outline=(20, 20, 20))
        label = str(index)
        bounds = draw.textbbox((0, 0), label, font=small_font)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        draw.text(
            (
                x0 + (cell_size - text_width) / 2,
                y0 + (cell_size - text_height) / 2 - bounds[1],
            ),
            label,
            fill=(255, 255, 255),
            font=small_font,
            stroke_width=1,
            stroke_fill=(20, 20, 20),
        )
    return canvas


def _agent_colors(count: int) -> list[tuple[int, int, int]]:
    golden_ratio = 0.618033988749895
    colors = []
    for index in range(count):
        hue = (index * golden_ratio) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.72, 0.82)
        colors.append(
            (
                round(255 * red),
                round(255 * green),
                round(255 * blue),
            )
        )
    return colors


def _font(size: int, *, bold: bool) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def _resolve_device(
    device: str | torch.device,
) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(device)


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_path = (
        Path(args.output)
        if args.output is not None
        else checkpoint_path.with_name("episode.gif")
    )
    summary = generate_episode_gif(
        checkpoint_path,
        output_path,
        max_episode_steps=args.max_episode_steps,
        episode_seed=args.episode_seed,
        mode=args.mode,
        action_seed=args.action_seed,
        fps=args.fps,
        cell_size=args.cell_size,
        device=args.device,
    )
    print(
        " ".join(
            f"{name}={value}"
            for name, value in summary.items()
        )
    )


if __name__ == "__main__":
    main()
