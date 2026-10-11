"""Plot sampled and exact-expected Level 0–5 G4 payoff matrices."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
G4 = ROOT.parents[1] / "benchmark" / "G4_colonel_blotto"
LEVELS = range(6)
GROUPS = range(1, 6)
VARIANTS = (3, 4)
SAMPLED_FIELDS = ("variant", "question_id", "focal_player", "own_level",
                  "opponent_level", "role_rounds", "cumulative_reward")
EXPECTED_FIELDS = ("variant", "question_id", "focal_player", "own_level",
                   "opponent_level", "role_rounds", "expected_reward_fraction",
                   "expected_reward_decimal")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scorer() -> Any:
    path = G4 / "score" / "score.py"
    spec = importlib.util.spec_from_file_location("g4_score_for_heatmap", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import G4 scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def empty_matrix() -> list[list[int]]:
    return [[0 for _ in LEVELS] for _ in LEVELS]


def sampled_group(game: dict[str, Any], action: dict[str, Any],
                  scorer: Any) -> tuple[list[list[int]], list[list[int]]]:
    if game["question_id"] != action["question_id"]:
        raise ValueError("Game/action question IDs do not match")
    if action["policy_version"] != "g4_level_k_v2" or action["levels"] != list(LEVELS):
        raise ValueError("Unexpected G4 policy version or levels")
    if len(game["rounds"]) != 15 or len(action["rounds"]) != 15:
        raise ValueError("Each G4 setting must contain 15 rounds")
    p1, p2 = empty_matrix(), empty_matrix()
    for first, second in product(LEVELS, repeat=2):
        result = scorer.score_levels(game, action, first, second)
        totals = result["total_reward"]
        if totals["player_1"] != -totals["player_2"]:
            raise ValueError("G4 rewards must be zero-sum")
        p1[second][first] = totals["player_1"]
        p2[first][second] = totals["player_2"]
    return p1, p2


def sampled_rows(variant: str, question_id: str, role: str,
                 matrix: list[list[int]], role_rounds: int) -> list[dict[str, Any]]:
    return [{
        "variant": variant,
        "question_id": question_id,
        "focal_player": role,
        "own_level": own,
        "opponent_level": opponent,
        "role_rounds": role_rounds,
        "cumulative_reward": matrix[opponent][own],
    } for opponent, own in product(LEVELS, repeat=2)]


def expected_rows(variant: str, matrix: list[list[Fraction]],
                  role_rounds: int) -> list[dict[str, Any]]:
    return [{
        "variant": variant,
        "question_id": f"G4-{variant}-ALL",
        "focal_player": "both_roles",
        "own_level": own,
        "opponent_level": opponent,
        "role_rounds": role_rounds,
        "expected_reward_fraction": str(matrix[opponent][own]),
        "expected_reward_decimal": f"{float(matrix[opponent][own]):.10f}",
    } for opponent, own in product(LEVELS, repeat=2)]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def expected_variant(game: dict[str, Any], action: dict[str, Any],
                     scorer: Any, group_count: int) -> list[list[Fraction]]:
    """Both roles over all groups, integrating each policy's complete support."""
    matrix = [[Fraction(0) for _ in LEVELS] for _ in LEVELS]
    rounds_by_resource: dict[int, list[int]] = {}
    for number, record in enumerate(game["rounds"], start=1):
        rounds_by_resource.setdefault(record["resources_per_player"], []).append(number)
    for resources, rounds in rounds_by_resource.items():
        policies = action["policies"][str(resources)]
        representative_round = rounds[0]
        multiplier = 2 * group_count * len(rounds)
        for opponent, own in product(LEVELS, repeat=2):
            own_support = policies[str(own)]["support"]
            opponent_support = policies[str(opponent)]["support"]
            net = sum(scorer.score_round(game, representative_round, left, right)
                      ["player_1_reward"]
                      for left, right in product(own_support, opponent_support))
            matrix[opponent][own] += multiplier * Fraction(
                net, len(own_support) * len(opponent_support))
    return matrix


def check_antisymmetry(matrix: list[list[int | Fraction]], label: str) -> None:
    for opponent, own in product(LEVELS, repeat=2):
        if matrix[opponent][own] != -matrix[own][opponent]:
            raise ValueError(f"{label} is not antisymmetric at ({opponent}, {own})")


def check_best_responses(matrix: list[list[Fraction]], label: str) -> None:
    for opponent in range(5):
        row = matrix[opponent]
        if row[opponent + 1] != max(row):
            raise ValueError(f"{label}: Level {opponent + 1} is not an exact "
                             f"best response to Level {opponent}")


def draw_heatmap(matrix: list[list[int | Fraction]], variant: str,
                 kind: str, role_rounds: int, limit: float, stem: Path) -> None:
    values = [[float(value) for value in row] for row in matrix]
    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit,
                        interpolation="nearest", aspect="equal")
    axis.set_xticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_yticks(list(LEVELS), labels=[str(level) for level in LEVELS])
    axis.set_xlabel("Own cognitive level")
    axis.set_ylabel("Opponent cognitive level")
    axis.tick_params(length=0)
    for opponent, row in enumerate(matrix):
        for own, value in enumerate(row):
            red, green, blue, _ = image.cmap(image.norm(float(value)))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            label = str(value) if kind == "Sampled" else f"{float(value):.2f}"
            axis.text(own, opponent, label, ha="center", va="center", fontsize=9,
                      color="black" if luminance > 0.55 else "white")
    fig.suptitle(f"G4 {variant} — {kind} cumulative reward", fontsize=15)
    axis.set_title(f"5 groups · {role_rounds} role-rounds per cell", fontsize=11)
    fig.colorbar(image, ax=axis, shrink=0.82, label="Cumulative net reward")
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path, battlefields_to_plot: tuple[int, ...] = VARIANTS) -> None:
    scorer = load_scorer()
    output.mkdir(parents=True, exist_ok=True)
    for battlefields in battlefields_to_plot:
        variant = f"{battlefields}F"
        group_results = []
        all_rows = []
        first_game = first_action = None
        for group in GROUPS:
            question_id = f"G4-{variant}-Q{group:02d}"
            game = load_json(G4 / "game" / f"{question_id}.json")
            action = load_json(G4 / "action" / f"{question_id}.json")
            if game["question_id"] != question_id or game["battlefield_count"] != battlefields:
                raise ValueError(f"Unexpected game metadata in {question_id}")
            if first_game is None:
                first_game, first_action = game, action
            else:
                if action["policies"] != first_action["policies"]:
                    raise ValueError(f"Strategy differs across {variant} groups")
                if game["rounds"] != first_game["rounds"]:
                    raise ValueError(f"Resource schedule differs across {variant} groups")
            p1, p2 = sampled_group(game, action, scorer)
            group_results.append((p1, p2))
            all_rows.extend(sampled_rows(variant, question_id, "player_1", p1, 15))
            all_rows.extend(sampled_rows(variant, question_id, "player_2", p2, 15))

        sampled = [[sum(p1[opponent][own] + p2[opponent][own]
                        for p1, p2 in group_results)
                    for own in LEVELS] for opponent in LEVELS]
        expected = expected_variant(first_game, first_action, scorer, len(GROUPS))
        check_antisymmetry(sampled, f"{variant} sampled")
        check_antisymmetry(expected, f"{variant} expected")
        check_best_responses(expected, variant)
        role_rounds = 2 * len(GROUPS) * len(first_game["rounds"])
        total_rows = sampled_rows(variant, f"G4-{variant}-ALL", "both_roles",
                                  sampled, role_rounds)
        write_csv(output / f"G4_{variant}_all_sampled_scores.csv",
                  all_rows + total_rows, SAMPLED_FIELDS)
        write_csv(output / f"G4_{variant}_total_sampled_scores.csv",
                  total_rows, SAMPLED_FIELDS)
        write_csv(output / f"G4_{variant}_total_expected_scores.csv",
                  expected_rows(variant, expected, role_rounds), EXPECTED_FIELDS)
        limit = max(1.0, max(abs(float(value))
                             for matrix in (sampled, expected)
                             for row in matrix for value in row))
        draw_heatmap(sampled, variant, "Sampled", role_rounds, limit,
                     output / f"G4_{variant}_sampled_heatmap")
        draw_heatmap(expected, variant, "Expected", role_rounds, limit,
                     output / f"G4_{variant}_expected_heatmap")
        print(f"Created {variant} sampled + exact expected heatmaps and CSVs; "
              f"{role_rounds} role-rounds per cell.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--battlefields", type=int, nargs="+", choices=VARIANTS,
                        default=list(VARIANTS), help="Plot only selected variants")
    args = parser.parse_args()
    generate(args.output, tuple(sorted(set(args.battlefields))))


if __name__ == "__main__":
    main()
