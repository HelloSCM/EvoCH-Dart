"""Plot cumulative Level 0–5 rewards: all G1 settings and the G2 game."""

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


ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT.parents[1] / "benchmark"
G1 = BENCHMARK / "G1_matrix_game"
G2 = BENCHMARK / "G2_gap_bonus_number_choice"
LEVELS = range(6)
CSV_FIELDS = ("task_id", "question_id", "focal_player", "own_level",
              "opponent_level", "rounds", "cumulative_reward")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scorer(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_matrix(game: dict[str, Any], action: dict[str, Any],
                   scorer: Any, focal_player: str) -> tuple[list[list[int]], list[dict]]:
    if game["question_id"] != action["question_id"]:
        raise ValueError("Game/action question IDs do not match")
    if action["levels"] != list(LEVELS):
        raise ValueError("Expected Level 0–5 actions")
    if len(game["rounds"]) != len(action["rounds"]):
        raise ValueError("Game/action round counts do not match")
    if focal_player not in ("player_1", "player_2"):
        raise ValueError(f"Invalid focal player: {focal_player}")

    matrix = []
    rows = []
    for opponent_level in LEVELS:
        row = []
        for own_level in LEVELS:
            p1_level = own_level if focal_player == "player_1" else opponent_level
            p2_level = opponent_level if focal_player == "player_1" else own_level
            p1_actions = [record["player_1"]["actions"][str(p1_level)]
                          for record in action["rounds"]]
            p2_actions = [record["player_2"]["actions"][str(p2_level)]
                          for record in action["rounds"]]
            result = scorer.score_game(game, p1_actions, p2_actions)
            reward = result["total_reward"][focal_player]
            if len(result["rounds"]) != len(game["rounds"]):
                raise ValueError("Scorer returned the wrong number of rounds")
            row.append(reward)
            rows.append({
                "task_id": game["task_id"],
                "question_id": game["question_id"],
                "focal_player": focal_player,
                "own_level": own_level,
                "opponent_level": opponent_level,
                "rounds": len(game["rounds"]),
                "cumulative_reward": reward,
            })
        matrix.append(row)
    return matrix, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def draw_panel(axis: Any, matrix: list[list[int]], title: str,
               low: int, high: int) -> Any:
    image = axis.imshow(matrix, cmap="coolwarm", vmin=low, vmax=high,
                        interpolation="nearest", aspect="equal")
    axis.set_title(title, fontsize=12)
    axis.set_xticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_yticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level")
    axis.tick_params(length=0)
    for opponent_level, row in enumerate(matrix):
        for own_level, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(own_level, opponent_level, str(value),
                      ha="center", va="center", fontsize=9,
                      color="black" if luminance > 0.55 else "white")
    return image


def save_figure(fig: Any, stem: Path) -> None:
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def generate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    g1_data = []
    g1_scorer = load_scorer(G1 / "score" / "score.py", "g1_score_for_heatmap")
    for number in range(1, 11):
        question_id = f"G1-Q{number:02d}"
        game = load_json(G1 / "game" / f"{question_id}.json")
        action = load_json(G1 / "action" / f"{question_id}.json")
        player_1_matrix, player_1_rows = compute_matrix(
            game, action, g1_scorer, "player_1")
        player_2_matrix, player_2_rows = compute_matrix(
            game, action, g1_scorer, "player_2")
        question_rows = player_1_rows + player_2_rows
        write_csv(output / f"{question_id}_scores.csv", question_rows)
        g1_data.append((game, player_1_matrix, player_2_matrix))

    # Each focal role contributes ten rounds in each of the ten G1 settings.
    g1_rounds = sum(2 * len(game["rounds"]) for game, _, _ in g1_data)
    g1_matrix = [[sum(p1[opponent][own] + p2[opponent][own]
                      for _, p1, p2 in g1_data)
                  for own in LEVELS] for opponent in LEVELS]
    g1_rows = [{
        "task_id": "G1_matrix_game",
        "question_id": "G1-ALL",
        "focal_player": "both_roles",
        "own_level": own,
        "opponent_level": opponent,
        "rounds": g1_rounds,
        "cumulative_reward": g1_matrix[opponent][own],
    } for opponent in LEVELS for own in LEVELS]
    write_csv(output / "G1_total_scores.csv", g1_rows)
    g1_values = [value for row in g1_matrix for value in row]
    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = draw_panel(axis, g1_matrix, "Both player roles summed",
                       min(g1_values), max(g1_values))
    fig.suptitle(f"G1 — 10 settings, {g1_rounds}-round cumulative reward", fontsize=15)
    fig.colorbar(image, ax=axis, shrink=0.82, label="Cumulative reward")
    save_figure(fig, output / "G1_total_heatmap")

    g2_game = load_json(G2 / "game" / "G2-Q01.json")
    g2_action = load_json(G2 / "action" / "G2-Q01.json")
    g2_scorer = load_scorer(G2 / "score" / "score.py", "g2_score_for_heatmap")
    g2_matrix, g2_rows = compute_matrix(g2_game, g2_action, g2_scorer, "player_1")
    g2_player_2_matrix, _ = compute_matrix(g2_game, g2_action, g2_scorer,
                                           "player_2")
    if g2_matrix != g2_player_2_matrix:
        raise ValueError("G2 was expected to be symmetric between players")
    write_csv(output / "G2-Q01_scores.csv", g2_rows)
    g2_values = [value for row in g2_matrix for value in row]
    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = draw_panel(axis, g2_matrix, "Focal player 1 (symmetric game)",
                       min(g2_values), max(g2_values))
    fig.suptitle("G2-Q01 — 10-round cumulative reward", fontsize=15)
    fig.colorbar(image, ax=axis, shrink=0.82, label="Cumulative reward")
    save_figure(fig, output / "G2-Q01_heatmap")
    write_csv(output / "all_scores.csv", g1_rows + g2_rows)

    # These figures were generated by the previous per-setting layout.
    for number in range(1, 11):
        for suffix in ("png", "svg"):
            obsolete = output / f"G1-Q{number:02d}_heatmap.{suffix}"
            if obsolete.exists():
                obsolete.unlink()
    print(f"Created 2 heatmaps (PNG + SVG) and score tables in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
