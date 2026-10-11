"""Plot cumulative Level 0–5 Kuhn poker rewards over all twenty G3 settings."""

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


ROOT = Path(__file__).resolve().parent
G3 = ROOT.parents[1] / "benchmark" / "G3_kuhn_poker"
LEVELS = range(6)
QUESTIONS = range(1, 21)
CSV_FIELDS = ("task_id", "question_id", "focal_player", "own_level",
              "opponent_level", "hands", "cumulative_reward")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scorer(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("g3_score_for_heatmap", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import G3 scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_rows(question_id: str, focal: str, matrix: list[list[int]],
               hands: int) -> list[dict[str, Any]]:
    return [{
        "task_id": "G3_kuhn_poker",
        "question_id": question_id,
        "focal_player": focal,
        "own_level": own,
        "opponent_level": opponent,
        "hands": hands,
        "cumulative_reward": matrix[opponent][own],
    } for opponent, own in product(LEVELS, repeat=2)]


def compute_question(game: dict[str, Any], action: dict[str, Any],
                     scorer: Any) -> tuple[list[list[int]], list[list[int]], list[dict]]:
    if game["task_id"] != "G3_kuhn_poker" or action["task_id"] != "G3_kuhn_poker":
        raise ValueError("Unexpected G3 task ID")
    if game["question_id"] != action["question_id"]:
        raise ValueError("Game/action question IDs do not match")
    if action.get("policy_version") != "g3_level_k_v2":
        raise ValueError("Expected G3 Level-0 card-strength policy version v2")
    if action["levels"] != list(LEVELS):
        raise ValueError("Expected Level 0–5 policies")
    if len(game["hands"]) != 20 or len(action["hands"]) != 20:
        raise ValueError("Expected exactly 20 paired game/action hands")

    p1 = [[0 for _ in LEVELS] for _ in LEVELS]
    p2 = [[0 for _ in LEVELS] for _ in LEVELS]
    for p1_level, p2_level in product(LEVELS, repeat=2):
        result = scorer.score_levels(game, action, p1_level, p2_level)
        if len(result["hands"]) != 20:
            raise ValueError("Scorer returned the wrong hand count")
        rewards = result["total_reward"]
        if rewards["player_1"] != -rewards["player_2"]:
            raise ValueError("G3 must be zero-sum")
        p1[p2_level][p1_level] = rewards["player_1"]
        p2[p1_level][p2_level] = rewards["player_2"]
    rows = (score_rows(game["question_id"], "player_1", p1, 20) +
            score_rows(game["question_id"], "player_2", p2, 20))
    return p1, p2, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def draw_heatmap(matrix: list[list[int]], hands_per_cell: int, stem: Path) -> None:
    limit = max(1, max(abs(value) for row in matrix for value in row))
    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit,
                        interpolation="nearest", aspect="equal")
    axis.set_title("Both player roles summed", fontsize=12)
    axis.set_xticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_yticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level")
    axis.tick_params(length=0)
    for opponent, row in enumerate(matrix):
        for own, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(own, opponent, str(value), ha="center", va="center",
                      fontsize=9, color="black" if luminance > 0.55 else "white")
    fig.suptitle(f"G3 — 20 settings, {hands_per_cell}-hand cumulative reward", fontsize=15)
    fig.colorbar(image, ax=axis, shrink=0.82, label="Cumulative net reward")
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path) -> None:
    scorer = load_scorer(G3 / "score" / "score.py")
    output.mkdir(parents=True, exist_ok=True)
    question_data = []
    all_rows = []
    total_hands = 0
    for number in QUESTIONS:
        question_id = f"G3-Q{number:02d}"
        game = load_json(G3 / "game" / f"{question_id}.json")
        action = load_json(G3 / "action" / f"{question_id}.json")
        if game["question_id"] != question_id:
            raise ValueError(f"Unexpected question ID in {question_id}")
        p1, p2, rows = compute_question(game, action, scorer)
        write_csv(output / f"{question_id}_scores.csv", rows)
        all_rows.extend(rows)
        question_data.append((p1, p2))
        total_hands += 2 * len(game["hands"])

    total = [[sum(p1[opponent][own] + p2[opponent][own]
                  for p1, p2 in question_data)
              for own in LEVELS] for opponent in LEVELS]
    for own, opponent in product(LEVELS, repeat=2):
        if total[opponent][own] != -total[own][opponent]:
            raise ValueError("Both-role G3 totals must be antisymmetric")

    total_rows = score_rows("G3-ALL", "both_roles", total, total_hands)
    write_csv(output / "G3_total_scores.csv", total_rows)
    write_csv(output / "all_scores.csv", all_rows + total_rows)
    draw_heatmap(total, total_hands, output / "G3_total_heatmap")
    print(f"Created G3 heatmap (PNG + SVG) and 20 per-setting score tables "
          f"in {output}; {total_hands} hands per cell.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
