"""Plot sampled and exact-expected Level 0–5 G5 auction payoff matrices."""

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
G5 = ROOT.parents[1] / "benchmark" / "G5_private_value_auction"
LEVELS = range(6)
VALUE_LIMITS = (10, 20)
GROUPS = range(1, 6)
SAMPLED_FIELDS = ("value_limit", "question_id", "focal_player", "own_level",
                  "opponent_level", "role_rounds", "cumulative_reward",
                  "mean_reward_per_role_round")
EXPECTED_FIELDS = ("value_limit", "question_id", "focal_player", "own_level",
                   "opponent_level", "role_rounds", "expected_reward_fraction",
                   "expected_reward_decimal", "mean_expected_reward_per_role_round")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scorer() -> Any:
    path = G5 / "score" / "score.py"
    spec = importlib.util.spec_from_file_location("g5_score_for_heatmap", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import G5 scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def empty_matrix() -> list[list[float]]:
    return [[0.0 for _ in LEVELS] for _ in LEVELS]


def sampled_group(game: dict[str, Any], action: dict[str, Any],
                  scorer: Any) -> tuple[list[list[float]], list[list[float]]]:
    if game["task_id"] != "G5_private_value_auction" or game["question_id"] != action["question_id"]:
        raise ValueError("Mismatched G5 game/action files")
    if action["policy_version"] != "g5_level_k_v1" or action["levels"] != list(LEVELS):
        raise ValueError("Unexpected G5 policy version or levels")
    if len(game["rounds"]) != 10 or len(action["rounds"]) != 10:
        raise ValueError("Each G5 setting must contain ten rounds")

    player_1, player_2 = empty_matrix(), empty_matrix()
    for first, second in product(LEVELS, repeat=2):
        totals = scorer.score_levels(game, action, first, second)["total_reward"]
        player_1[second][first] = totals["player_1"]
        player_2[first][second] = totals["player_2"]
    return player_1, player_2


def policy_distribution(policies: dict, value: int,
                        level: int) -> dict[int, Fraction]:
    policy = policies[str(value)][str(level)]
    probability = Fraction(policy["probability_per_action"])
    support = policy["support"]
    if (not support or len(support) != len(set(support))
            or any(type(bid) is not int or not 0 <= bid < value for bid in support)
            or probability <= 0 or len(support) * probability != 1):
        raise ValueError(f"Invalid G5 policy for value={value}, level={level}")
    return {bid: probability for bid in support}


def expected_matrix(policies: dict, value_limit: int,
                    role_rounds: int) -> list[list[Fraction]]:
    """Integrate both independent valuations and all policy randomness exactly."""
    by_value = {(value, level): policy_distribution(policies, value, level)
                for value in range(1, value_limit + 1) for level in LEVELS}
    opponent_bids = {}
    for level in LEVELS:
        marginal = [Fraction(0) for _ in range(value_limit)]
        for value in range(1, value_limit + 1):
            for bid, probability in by_value[value, level].items():
                marginal[bid] += probability / value_limit
        if sum(marginal) != 1:
            raise ValueError(f"Invalid opponent bid distribution for Level {level}")
        opponent_bids[level] = marginal

    matrix = [[Fraction(0) for _ in LEVELS] for _ in LEVELS]
    for opponent_level, own_level in product(LEVELS, repeat=2):
        marginal = opponent_bids[opponent_level]
        below = [sum(marginal[:bid], Fraction(0)) for bid in range(value_limit)]
        per_round = Fraction(0)
        for own_value in range(1, value_limit + 1):
            for own_bid, own_probability in by_value[own_value, own_level].items():
                share = below[own_bid] + marginal[own_bid] / 2
                per_round += (own_probability / value_limit) * (own_value - own_bid) * share
        matrix[opponent_level][own_level] = role_rounds * per_round

    for opponent_level in range(5):
        if matrix[opponent_level][opponent_level + 1] != max(matrix[opponent_level]):
            raise ValueError(f"Level {opponent_level + 1} is not a best response to "
                             f"Level {opponent_level}")
    return matrix


def sampled_rows(value_limit: int, question_id: str, focal_player: str,
                 matrix: list[list[float]], role_rounds: int) -> list[dict[str, Any]]:
    return [{
        "value_limit": value_limit, "question_id": question_id,
        "focal_player": focal_player, "own_level": own,
        "opponent_level": opponent, "role_rounds": role_rounds,
        "cumulative_reward": matrix[opponent][own],
        "mean_reward_per_role_round": matrix[opponent][own] / role_rounds,
    } for opponent, own in product(LEVELS, repeat=2)]


def expected_rows(value_limit: int, matrix: list[list[Fraction]],
                  role_rounds: int) -> list[dict[str, Any]]:
    return [{
        "value_limit": value_limit, "question_id": f"G5-K{value_limit}-ALL",
        "focal_player": "both_roles", "own_level": own,
        "opponent_level": opponent, "role_rounds": role_rounds,
        "expected_reward_fraction": str(matrix[opponent][own]),
        "expected_reward_decimal": f"{float(matrix[opponent][own]):.10f}",
        "mean_expected_reward_per_role_round":
            f"{float(matrix[opponent][own] / role_rounds):.10f}",
    } for opponent, own in product(LEVELS, repeat=2)]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_sampled_rows(output: Path) -> list[dict[str, Any]]:
    """Keep already generated variants when only one K is redrawn."""
    rows = []
    for value_limit in VALUE_LIMITS:
        for group in GROUPS:
            path = output / f"G5-K{value_limit}-Q{group:02d}_scores.csv"
            if path.exists():
                with path.open(encoding="utf-8", newline="") as handle:
                    rows.extend(csv.DictReader(handle))
        path = output / f"G5_K{value_limit}_total_sampled_scores.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                rows.extend(csv.DictReader(handle))
    return rows


def draw_heatmap(matrix: list[list[float | Fraction]], value_limit: int,
                 kind: str, role_rounds: int, limit: float, stem: Path) -> None:
    values = [[float(value) for value in row] for row in matrix]
    fig, axis = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    image = axis.imshow(values, cmap="coolwarm", vmin=0, vmax=limit,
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
            axis.text(own, opponent, f"{float(value):.1f}",
                      ha="center", va="center", fontsize=9,
                      color="black" if luminance > 0.55 else "white")
    fig.suptitle(f"G5 · K={value_limit} · {kind} cumulative reward", fontsize=15)
    axis.set_title(f"{role_rounds} role-rounds per cell", fontsize=11)
    fig.colorbar(image, ax=axis, shrink=0.82, label="Cumulative net reward")
    for suffix in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(output: Path, limits: tuple[int, ...] = VALUE_LIMITS,
             groups: tuple[int, ...] = tuple(GROUPS)) -> None:
    scorer = load_scorer()
    output.mkdir(parents=True, exist_ok=True)
    for value_limit in limits:
        groups_data = []
        first_policies = None
        role_rounds = 0
        for group in groups:
            question_id = f"G5-K{value_limit}-Q{group:02d}"
            game = load_json(G5 / "game" / f"{question_id}.json")
            action = load_json(G5 / "action" / f"{question_id}.json")
            if (game["question_id"] != question_id
                    or game["setting"]["value_limit"] != value_limit):
                raise ValueError(f"Unexpected G5 metadata in {question_id}")
            if first_policies is None:
                first_policies = action["policies"]
            elif action["policies"] != first_policies:
                raise ValueError(f"Policies differ across K={value_limit} groups")

            player_1, player_2 = sampled_group(game, action, scorer)
            groups_data.append((player_1, player_2))
            rounds = len(game["rounds"])
            role_rounds += 2 * rounds
            rows = (sampled_rows(value_limit, question_id, "player_1", player_1, rounds)
                    + sampled_rows(value_limit, question_id, "player_2", player_2, rounds))
            write_csv(output / f"{question_id}_scores.csv", rows, SAMPLED_FIELDS)

        sampled = [[sum(p1[opponent][own] + p2[opponent][own]
                        for p1, p2 in groups_data)
                    for own in LEVELS] for opponent in LEVELS]
        expected = expected_matrix(first_policies, value_limit, role_rounds)
        total_rows = sampled_rows(value_limit, f"G5-K{value_limit}-ALL",
                                  "both_roles", sampled, role_rounds)
        write_csv(output / f"G5_K{value_limit}_total_sampled_scores.csv",
                  total_rows, SAMPLED_FIELDS)
        write_csv(output / f"G5_K{value_limit}_total_expected_scores.csv",
                  expected_rows(value_limit, expected, role_rounds), EXPECTED_FIELDS)
        limit = max(1.0, max(float(value)
                             for matrix in (sampled, expected)
                             for row in matrix for value in row))
        draw_heatmap(sampled, value_limit, "Sampled", role_rounds, limit,
                     output / f"G5_K{value_limit}_sampled_heatmap")
        draw_heatmap(expected, value_limit, "Exact expected", role_rounds, limit,
                     output / f"G5_K{value_limit}_expected_heatmap")
        print(f"Created K={value_limit} sampled + exact expected heatmaps "
              f"({role_rounds} role-rounds per cell).")
    write_csv(output / "all_sampled_scores.csv",
              collect_sampled_rows(output), SAMPLED_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--k", type=int, nargs="+", choices=VALUE_LIMITS,
                        default=list(VALUE_LIMITS))
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    args = parser.parse_args()
    generate(args.output, tuple(sorted(set(args.k))), tuple(sorted(set(args.groups))))


if __name__ == "__main__":
    main()
