"""Plot sampled ten-round G7 rewards against pure and mixed opponent profiles."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parent
G7 = ROOT.parents[1] / "benchmark" / "G7_beauty_contest"
QUESTION_ID = "G7-Q01"
LEVELS = tuple(range(6))
MIXED_KEYS = (
    "5*(1)+4*(2)",
    "3*(2)+6*(3)",
    "8*(3)+1*(4)",
    "3*(1)+3*(2)+3*(3)",
    "5*(2)+3*(3)+1*(4)",
)
PROFILES = tuple(str(level) for level in LEVELS) + MIXED_KEYS
LABELS = {**{str(level): f"Level {level}" for level in LEVELS},
          **{key: f"Multi-{index}" for index, key in enumerate(MIXED_KEYS, start=1)}}
TOTAL_FIELDS = ("task_id", "question_id", "own_level", "opponent_profile",
                "opponent_label", "rounds", "cumulative_reward",
                "cumulative_reward_exact", "mean_reward_per_round")
ROUND_FIELDS = ("task_id", "question_id", "round", "own_level",
                "opponent_profile", "opponent_label", "own_action",
                "reward", "reward_exact")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def focal_action(row: dict[str, Any], own_level: int, seed: int,
                 generator: Any) -> int:
    policy = row["policies"][str(own_level)]
    if own_level == 0:
        return generator.sampled_action(seed, row["round"], 1, 0,
                                        policy["support"])
    support = policy["support"]
    if len(support) != 1:
        raise ValueError("G7 Level 1–5 should have deterministic actions")
    return support[0]


def score_matrix(game: dict[str, Any], action: dict[str, Any], scorer: Any,
                 generator: Any) -> tuple[list[list[float]], list[dict[str, Any]],
                                          list[dict[str, Any]]]:
    if (game["task_id"] != "G7_beauty_contest"
            or action["task_id"] != game["task_id"]
            or game["question_id"] != QUESTION_ID
            or action["question_id"] != game["question_id"]):
        raise ValueError("Mismatched G7 game/action files")
    if action["policy_version"] != "g7_level_k_mean_v1":
        raise ValueError("Unexpected G7 policy version")
    if action["levels"] != list(LEVELS) or len(game["rounds"]) != 10 \
            or len(action["rounds"]) != 10:
        raise ValueError("Expected six levels and ten rounds")
    if tuple(action["opponent_level_profiles"]) != PROFILES:
        raise ValueError("Unexpected G7 opponent profile order")

    matrix: list[list[float]] = []
    total_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    seed = action["sampling"]["base_seed"]
    for profile in PROFILES:
        matrix_row = []
        for own_level in LEVELS:
            own_actions = [focal_action(row, own_level, seed, generator)
                           for row in action["rounds"]]
            scored = scorer.score_profile(game, action, profile, own_actions)
            rewards = [Fraction(row["reward_fractions"]["player_1"])
                       for row in scored["rounds"]]
            exact_total = sum(rewards, Fraction(0))
            if exact_total != Fraction(scored["total_reward_exact"]["player_1"]):
                raise ValueError("G7 scorer total differs from round rewards")
            cumulative = float(exact_total)
            matrix_row.append(cumulative)
            total_rows.append({
                "task_id": game["task_id"], "question_id": QUESTION_ID,
                "own_level": own_level, "opponent_profile": profile,
                "opponent_label": LABELS[profile], "rounds": 10,
                "cumulative_reward": cumulative,
                "cumulative_reward_exact": str(exact_total),
                "mean_reward_per_round": float(exact_total / 10),
            })
            for number, (own_action, reward) in enumerate(
                    zip(own_actions, rewards), start=1):
                round_rows.append({
                    "task_id": game["task_id"], "question_id": QUESTION_ID,
                    "round": number, "own_level": own_level,
                    "opponent_profile": profile, "opponent_label": LABELS[profile],
                    "own_action": own_action, "reward": float(reward),
                    "reward_exact": str(reward),
                })
        matrix.append(matrix_row)
    return matrix, total_rows, round_rows


def draw_heatmap(matrix: list[list[float]], profiles: tuple[str, ...],
                 own_levels: tuple[int, ...], stem: Path, focused: bool) -> None:
    rows = [PROFILES.index(profile) for profile in profiles]
    cols = [LEVELS.index(level) for level in own_levels]
    view = [[matrix[row][col] for col in cols] for row in rows]
    values = [value for row in view for value in row]
    low, high = min(values), max(values)
    if focused:
        # As in G6, the focused panel uses a local scale for relative differences.
        norm = Normalize(vmin=low, vmax=high if high > low else low + 1)
    else:
        norm = Normalize(vmin=0, vmax=high if high > 0 else 1)

    fig, axis = plt.subplots(figsize=(8.2, 9.5 if focused else 10.2),
                             constrained_layout=True)
    image = axis.imshow(view, cmap="coolwarm", norm=norm,
                        interpolation="nearest", aspect="equal")
    axis.set_xticks(range(len(own_levels)), labels=[str(level) for level in own_levels])
    axis.set_yticks(range(len(profiles)), labels=[LABELS[profile] for profile in profiles])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level / composition")
    axis.tick_params(length=0)
    for row_index, row in enumerate(view):
        for col_index, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(col_index, row_index, f"{value:.2f}",
                      ha="center", va="center", fontsize=9,
                      color="black" if luminance > 0.55 else "white")
    fig.suptitle("G7 — ten-player Beauty Contest · sampled cumulative reward",
                 fontsize=15)
    subtitle = "One 10-round question · focal player reward per cell"
    if focused:
        subtitle += " · local color scale"
    axis.set_title(subtitle, fontsize=10)
    fig.colorbar(image, ax=axis, shrink=0.8,
                 label="Cumulative reward across 10 rounds")
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path) -> None:
    game = load_json(G7 / "game" / f"{QUESTION_ID}.json")
    action = load_json(G7 / "action" / f"{QUESTION_ID}.json")
    scorer = load_module("g7_score_for_heatmap", G7 / "score" / "score.py")
    generator = load_module("g7_generator_for_heatmap", G7 / "generate.py")
    matrix, totals, rounds = score_matrix(game, action, scorer, generator)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "G7_total_scores.csv", TOTAL_FIELDS, totals)
    write_csv(output / "G7_round_scores.csv", ROUND_FIELDS, rounds)
    draw_heatmap(matrix, PROFILES, LEVELS, output / "G7_total_heatmap", False)
    focused_profiles = tuple(str(level) for level in range(1, 6)) + MIXED_KEYS
    draw_heatmap(matrix, focused_profiles, tuple(range(1, 6)),
                 output / "G7_levels_1_to_5_heatmap", True)
    print(f"Created two G7 heatmaps (PNG + SVG), 66 totals and 660 round scores in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
