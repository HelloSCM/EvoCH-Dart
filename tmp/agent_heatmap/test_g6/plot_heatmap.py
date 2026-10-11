"""Plot sampled Level 0–5 rewards across all G6 common-value auctions."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm


ROOT = Path(__file__).resolve().parent
G6 = ROOT.parents[1] / "benchmark" / "G6_common_value_auction"
LEVELS = range(6)
GROUPS = range(1, 11)
CSV_FIELDS = ("task_id", "question_id", "focal_player", "own_level",
              "opponent_level", "role_rounds", "cumulative_reward",
              "mean_reward_per_role_round")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scorer() -> Any:
    path = G6 / "score" / "score.py"
    spec = importlib.util.spec_from_file_location("g6_score_for_heatmap", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def empty_matrix() -> list[list[float]]:
    return [[0.0 for _ in LEVELS] for _ in LEVELS]


def sampled_group(game: dict[str, Any], action: dict[str, Any],
                  scorer: Any) -> tuple[list[list[float]], list[list[float]]]:
    if (game["task_id"] != "G6_common_value_auction"
            or game["question_id"] != action["question_id"]
            or game["task_id"] != action["task_id"]):
        raise ValueError("Mismatched G6 game/action files")
    if action["policy_version"] != "g6_level_k_v1" or action["levels"] != list(LEVELS):
        raise ValueError("Unexpected G6 policy version or levels")
    if len(game["rounds"]) != 10 or len(action["rounds"]) != 10:
        raise ValueError("Each G6 setting must contain ten rounds")

    player_1, player_2 = empty_matrix(), empty_matrix()
    for first, second in product(LEVELS, repeat=2):
        totals = scorer.score_levels(game, action, first, second)["total_reward"]
        player_1[second][first] = totals["player_1"]
        player_2[first][second] = totals["player_2"]
    return player_1, player_2


def score_rows(question_id: str, role: str, matrix: list[list[float]],
               role_rounds: int) -> list[dict[str, Any]]:
    return [{
        "task_id": "G6_common_value_auction",
        "question_id": question_id,
        "focal_player": role,
        "own_level": own,
        "opponent_level": opponent,
        "role_rounds": role_rounds,
        "cumulative_reward": matrix[opponent][own],
        "mean_reward_per_role_round": matrix[opponent][own] / role_rounds,
    } for opponent, own in product(LEVELS, repeat=2)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def draw_heatmap(matrix: list[list[float]], role_rounds: int, stem: Path,
                 first_level: int = 0) -> None:
    levels = list(range(first_level, max(LEVELS) + 1))
    view = [row[first_level:] for row in matrix[first_level:]]
    values = [value for row in view for value in row]
    low, high = min(values), max(values)
    if first_level > 0:
        # The focused panel compares relative differences among Levels 1–5.
        norm = Normalize(vmin=low, vmax=high)
    elif low < 0 < high:
        norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    elif low >= 0:
        norm = Normalize(vmin=0, vmax=high)
    else:
        norm = Normalize(vmin=low, vmax=0)

    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.imshow(view, cmap="coolwarm", norm=norm,
                        interpolation="nearest", aspect="equal")
    axis.set_xticks(range(len(levels)), labels=[str(level) for level in levels])
    axis.set_yticks(range(len(levels)), labels=[str(level) for level in levels])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level")
    axis.tick_params(length=0)
    for opponent, row in enumerate(view):
        for own, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(own, opponent, f"{value:g}", ha="center", va="center",
                      fontsize=9, color="black" if luminance > 0.55 else "white")
    title = ("G6 — Levels 1–5 · sampled cumulative reward" if first_level
             else "G6 — common-value auction · sampled cumulative reward")
    fig.suptitle(title, fontsize=15)
    subtitle = f"10 settings · {role_rounds} player-role rounds per cell"
    if first_level:
        subtitle += " · local color scale"
    axis.set_title(subtitle, fontsize=11)
    colorbar_label = ("Cumulative net reward (Level 1–5 scale)" if first_level
                      else "Cumulative net reward")
    fig.colorbar(image, ax=axis, shrink=0.82, label=colorbar_label)
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path) -> None:
    scorer = load_scorer()
    group_data = []
    all_rows = []
    role_rounds = 0
    for group in GROUPS:
        question_id = f"G6-Q{group:02d}"
        game = load_json(G6 / "game" / f"{question_id}.json")
        action = load_json(G6 / "action" / f"{question_id}.json")
        if game["question_id"] != question_id:
            raise ValueError(f"Unexpected G6 metadata in {question_id}")
        player_1, player_2 = sampled_group(game, action, scorer)
        group_data.append((question_id, player_1, player_2, len(game["rounds"])))
        role_rounds += 2 * len(game["rounds"])

    total = [[sum(p1[opponent][own] + p2[opponent][own]
                  for _, p1, p2, _ in group_data)
              for own in LEVELS] for opponent in LEVELS]
    output.mkdir(parents=True, exist_ok=True)
    for question_id, p1, p2, rounds in group_data:
        rows = (score_rows(question_id, "player_1", p1, rounds)
                + score_rows(question_id, "player_2", p2, rounds))
        write_csv(output / f"{question_id}_scores.csv", rows)
        all_rows.extend(rows)
    total_rows = score_rows("G6-ALL", "both_roles", total, role_rounds)
    write_csv(output / "G6_total_scores.csv", total_rows)
    write_csv(output / "all_scores.csv", all_rows + total_rows)
    draw_heatmap(total, role_rounds, output / "G6_total_heatmap")
    draw_heatmap(total, role_rounds, output / "G6_levels_1_to_5_heatmap",
                 first_level=1)
    print(f"Created G6 full and Level 1–5 heatmaps (PNG + SVG), "
          f"10 score tables, and totals in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
