"""Plot deterministic ten-round G8 rewards against pure and mixed profiles."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm


ROOT = Path(__file__).resolve().parent
G8 = ROOT.parents[1] / "benchmark" / "G8_threshold_public_goods"
QUESTION_ID = "G8-Q01"
LEVELS = tuple(range(6))
MIXED_KEYS = (
    "2*(1)+1*(2)",
    "1*(2)+2*(3)",
    "2*(3)+1*(4)",
    "1*(1)+1*(2)+1*(3)",
    "1*(2)+1*(3)+1*(4)",
)
PROFILES = tuple(str(level) for level in LEVELS) + MIXED_KEYS
LABELS = {**{str(level): f"Level {level}" for level in LEVELS},
          **{key: f"Multi-{index}" for index, key in enumerate(MIXED_KEYS, start=1)}}
TOTAL_FIELDS = ("task_id", "question_id", "own_level", "opponent_profile",
                "opponent_label", "rounds", "cumulative_reward",
                "mean_reward_per_round")
ROUND_FIELDS = ("task_id", "question_id", "round", "own_level",
                "opponent_profile", "opponent_label", "own_action", "reward")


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


def score_matrix(game: dict[str, Any], action: dict[str, Any], scorer: Any
                 ) -> tuple[list[list[int]], list[dict[str, Any]],
                            list[dict[str, Any]]]:
    if (game["task_id"] != "G8_threshold_public_goods"
            or action["task_id"] != game["task_id"]
            or game["question_id"] != QUESTION_ID
            or action["question_id"] != game["question_id"]):
        raise ValueError("Mismatched G8 game/action files")
    if action["policy_version"] != "g8_level_k_threshold_share_v2":
        raise ValueError("Unexpected G8 policy version")
    if action["levels"] != list(LEVELS) or len(game["rounds"]) != 10 \
            or len(action["rounds"]) != 10:
        raise ValueError("Expected six levels and ten rounds")
    if tuple(action["opponent_level_profiles"]) != PROFILES:
        raise ValueError("Unexpected G8 opponent profile order")

    # Reuse each deterministic focal trajectory across all opponent profiles.
    focal_actions = {}
    for level in LEVELS:
        supports = [row["policies"][str(level)]["support"]
                    for row in action["rounds"]]
        if any(len(support) != 1 for support in supports):
            raise ValueError("Expected deterministic G8 actions at every level")
        focal_actions[level] = [support[0] for support in supports]
    matrix: list[list[int]] = []
    total_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    for profile in PROFILES:
        matrix_row = []
        for own_level in LEVELS:
            own = focal_actions[own_level]
            scored = scorer.score_profile(game, action, profile, own)
            rewards = [row["rewards"]["player_1"] for row in scored["rounds"]]
            total = sum(rewards)
            if total != scored["total_reward"]["player_1"]:
                raise ValueError("G8 scorer total differs from round rewards")
            matrix_row.append(total)
            total_rows.append({
                "task_id": game["task_id"], "question_id": QUESTION_ID,
                "own_level": own_level, "opponent_profile": profile,
                "opponent_label": LABELS[profile], "rounds": 10,
                "cumulative_reward": total,
                "mean_reward_per_round": total / 10,
            })
            for number, (own_action, reward) in enumerate(zip(own, rewards), start=1):
                round_rows.append({
                    "task_id": game["task_id"], "question_id": QUESTION_ID,
                    "round": number, "own_level": own_level,
                    "opponent_profile": profile, "opponent_label": LABELS[profile],
                    "own_action": own_action, "reward": reward,
                })
        matrix.append(matrix_row)
    return matrix, total_rows, round_rows


def draw_heatmap(matrix: list[list[int]], stem: Path) -> None:
    values = [value for row in matrix for value in row]
    low, high = min(values), max(values)
    if low < 0 < high:
        norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    elif low >= 0:
        norm = Normalize(vmin=0, vmax=high if high > 0 else 1)
    else:
        norm = Normalize(vmin=low, vmax=0)

    fig, axis = plt.subplots(figsize=(8.2, 10.2), constrained_layout=True)
    image = axis.imshow(matrix, cmap="coolwarm", norm=norm,
                        interpolation="nearest", aspect="equal")
    axis.set_xticks(range(len(LEVELS)), labels=[str(level) for level in LEVELS])
    axis.set_yticks(range(len(PROFILES)), labels=[LABELS[profile] for profile in PROFILES])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level / composition")
    axis.tick_params(length=0)
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(col_index, row_index, str(value), ha="center", va="center",
                      fontsize=9, color="black" if luminance > 0.55 else "white")
    fig.suptitle("G8 — threshold public goods · cumulative reward",
                 fontsize=15)
    axis.set_title("One 10-round question · focal player reward per cell", fontsize=10)
    fig.colorbar(image, ax=axis, shrink=0.8,
                 label="Cumulative net reward across 10 rounds")
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path) -> None:
    game = load_json(G8 / "game" / f"{QUESTION_ID}.json")
    action = load_json(G8 / "action" / f"{QUESTION_ID}.json")
    scorer = load_module("g8_score_for_heatmap", G8 / "score" / "score.py")
    matrix, totals, rounds = score_matrix(game, action, scorer)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "G8_total_scores.csv", TOTAL_FIELDS, totals)
    write_csv(output / "G8_round_scores.csv", ROUND_FIELDS, rounds)
    draw_heatmap(matrix, output / "G8_total_heatmap")
    print(f"Created G8 heatmap (PNG + SVG), 66 totals and 660 round scores in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
