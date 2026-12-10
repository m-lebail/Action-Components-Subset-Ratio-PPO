"""Plot one Figure 1 panel from locally reproduced training metrics."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator


METRIC = "train_mean_goals_completed_per_episode"
SEEDS = (1, 2, 3, 4, 5)
METHODS = (
    ("joint_component_ratio_ppo", "JR", "#0072B2", "-"),
    ("single_component_ratio_ppo", "SR", "#D55E00", "--"),
    (
        "single_component_ratio_ppo_with_mtw",
        "SR+MTW",
        "#009E73",
        "-.",
    ),
    (
        "adjacent_component_subset_ppo_k5",
        "AR-5",
        "#CC79A7",
        ":",
    ),
    (
        "adjacent_component_subset_ppo_k5_with_mtw",
        "AR-5+MTW",
        "#3C3C3C",
        (0, (5, 1)),
    ),
)


class IncompleteMethodError(RuntimeError):
    """Raised when an objective does not yet have five complete runs."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True, choices=(10, 30, 40, 50))
    parser.add_argument(
        "--factorization",
        required=True,
        choices=("independent", "autoregressive"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output PDF path (defaults to the corresponding local run directory).",
    )
    return parser.parse_args()


def load_curve(
    run_root: Path,
    config_root: Path,
    scenario: str,
    factorization: str,
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    config_path = config_root / scenario / factorization / f"{method}.yaml"
    with config_path.open(encoding="utf-8") as stream:
        expected_updates = int(yaml.safe_load(stream)["updates"])

    seed_steps = []
    seed_values = []
    for seed in SEEDS:
        run_name = f"{scenario}_{factorization}_{method}_seed{seed}"
        metrics_path = run_root / run_name / "metrics.csv"
        if not metrics_path.is_file():
            raise IncompleteMethodError(
                f"Missing seed {seed} metrics for {method}: {metrics_path}"
            )

        with metrics_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != expected_updates:
            raise IncompleteMethodError(
                f"Incomplete run for {method}, seed {seed}: found {len(rows)} "
                f"of {expected_updates} expected updates."
            )
        if not rows or "env_steps" not in rows[0] or METRIC not in rows[0]:
            raise IncompleteMethodError(
                f"Metrics for {method}, seed {seed} are currently being written."
            )

        seed_steps.append(
            np.asarray([float(row["env_steps"]) for row in rows], dtype=np.float64)
        )
        seed_values.append(
            np.asarray([float(row[METRIC]) for row in rows], dtype=np.float64)
        )

    reference_steps = seed_steps[0]
    if any(not np.array_equal(steps, reference_steps) for steps in seed_steps[1:]):
        raise RuntimeError(f"Seeds have inconsistent environment steps for {method}.")

    values = np.stack(seed_values)
    return reference_steps, values.mean(axis=0), values.std(axis=0, ddof=0)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    scenario = f"lifelong_n{args.n}_open"
    run_root = (
        repo_root
        / "lifelong_mapf"
        / "reproduction_runs"
        / scenario
        / args.factorization
    )
    config_root = repo_root / "lifelong_mapf" / "configs"
    output = args.output or run_root / f"lmapf_{args.factorization}_n{args.n}.pdf"

    curves = []
    for method, label, color, linestyle in METHODS:
        try:
            steps, mean, std = load_curve(
                run_root,
                config_root,
                scenario,
                args.factorization,
                method,
            )
        except IncompleteMethodError as error:
            print(f"Skipping {label}: {error}")
            continue
        curves.append((label, color, linestyle, steps, mean, std))

    if not curves:
        raise RuntimeError(
            "No objective currently has five complete local runs to plot."
        )

    figure, axis = plt.subplots(figsize=(3.25, 3.0), layout="constrained")
    for label, color, linestyle, steps, mean, std in curves:
        axis.plot(
            steps,
            mean,
            color=color,
            linestyle=linestyle,
            linewidth=1.2,
            label=label,
        )
        axis.fill_between(
            steps,
            mean - std,
            mean + std,
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )

    axis.set_xlabel("Environment step")
    axis.set_ylabel("Goals reached per episode")
    axis.set_xlim(left=0)
    axis.grid(alpha=0.25, linewidth=0.5)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.xaxis.set_major_formatter(EngFormatter(sep=""))
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        frameon=False,
        ncol=2,
        handlelength=2.0,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="pdf")
    plt.close(figure)

    print(f"Saved {output}")
    for label, _, _, _, mean, std in curves:
        print(f"{label}: final mean={mean[-1]:.6f}, std={std[-1]:.6f}")


if __name__ == "__main__":
    main()
