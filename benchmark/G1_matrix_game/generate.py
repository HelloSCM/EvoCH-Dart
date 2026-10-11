"""Generate the ten G1 games and their deterministic Level 0–5 action records."""

from __future__ import annotations

import argparse
import json
import random
from itertools import combinations, product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SHAPES = ((2, 2), (2, 3), (3, 2), (3, 3), (3, 4),
          (4, 3), (4, 4), (4, 5), (5, 4), (5, 5))
PAYOFF_VALUES = range(-5, 11)
PAYOFF_PAIRS = tuple(product(PAYOFF_VALUES, repeat=2))
LEVELS = range(6)
ROUNDS_PER_QUESTION = 10


def unique_argmax(values: list[int]) -> int | None:
    highest = max(values)
    winners = [index for index, value in enumerate(values) if value == highest]
    return winners[0] if len(winners) == 1 else None


def derive_actions(matrix: list[list[list[int]]]) -> dict | None:
    """Return both players' actions and L0 evidence, or None on any tie."""
    rows, cols = len(matrix), len(matrix[0])
    row_sums = [sum(matrix[row][col][0] for col in range(cols))
                for row in range(rows)]
    col_sums = [sum(matrix[row][col][1] for row in range(rows))
                for col in range(cols)]
    p1_first, p2_first = unique_argmax(row_sums), unique_argmax(col_sums)
    if p1_first is None or p2_first is None:
        return None

    p1_actions, p2_actions = [p1_first], [p2_first]
    for _ in range(1, 6):
        p1_values = [matrix[row][p2_actions[-1]][0] for row in range(rows)]
        p2_values = [matrix[p1_actions[-1]][col][1] for col in range(cols)]
        p1_next, p2_next = unique_argmax(p1_values), unique_argmax(p2_values)
        if p1_next is None or p2_next is None:
            return None
        p1_actions.append(p1_next)
        p2_actions.append(p2_next)

    return {
        "player_1": {
            "level_0_average_payoffs": {
                "numerators": {f"A{row + 1}": value for row, value in enumerate(row_sums)},
                "denominator": cols,
            },
            "level_1_assumed_opponent_action": f"B{p2_first + 1}",
            "actions": {str(level): f"A{action + 1}"
                        for level, action in zip(LEVELS, p1_actions)},
        },
        "player_2": {
            "level_0_average_payoffs": {
                "numerators": {f"B{col + 1}": value for col, value in enumerate(col_sums)},
                "denominator": rows,
            },
            "level_1_assumed_opponent_action": f"A{p1_first + 1}",
            "actions": {str(level): f"B{action + 1}"
                        for level, action in zip(LEVELS, p2_actions)},
        },
    }


def distinct_trajectories(round_actions: list[dict], number: int) -> bool:
    permitted_aliases = {(1, 5)} if number == 1 else set()
    for player in ("player_1", "player_2"):
        trajectories = {
            level: tuple(record[player]["actions"][str(level)]
                         for record in round_actions)
            for level in LEVELS
        }
        if any((trajectories[left] == trajectories[right]) !=
               ((left, right) in permitted_aliases)
               for left, right in combinations(LEVELS, 2)):
            return False
    return True


def generate_question(number: int, shape: tuple[int, int], seed: int) -> tuple[dict, dict]:
    question_id = f"G1-Q{number:02d}"
    rows, cols = shape
    rng = random.Random(seed + number)

    for question_attempt in range(1, 1001):
        game_rounds, action_rounds = [], []
        seen_matrices = set()
        for round_number in range(1, ROUNDS_PER_QUESTION + 1):
            for _ in range(100_000):
                sampled = rng.sample(PAYOFF_PAIRS, rows * cols)
                matrix = [[list(sampled[row * cols + col]) for col in range(cols)]
                          for row in range(rows)]
                matrix_key = tuple(sampled)
                if matrix_key in seen_matrices:
                    continue
                if len({p1 + p2 for p1, p2 in sampled}) < 2:
                    continue
                actions = derive_actions(matrix)
                if actions is None:
                    continue
                seen_matrices.add(matrix_key)
                game_rounds.append({
                    "round": round_number,
                    "shape": [rows, cols],
                    "payoff_matrix": matrix,
                    "checks": {"general_sum": True, "distinct_payoff_pairs": True},
                })
                action_rounds.append({"round": round_number, **actions})
                break
            else:
                raise RuntimeError(f"Could not fill {question_id} round {round_number}")

        if distinct_trajectories(action_rounds, number):
            game = {
                "task_id": "G1_matrix_game",
                "question_id": question_id,
                "setting": {"player_1_action_count": rows,
                            "player_2_action_count": cols},
                "player_1_actions": [f"A{row + 1}" for row in range(rows)],
                "player_2_actions": [f"B{col + 1}" for col in range(cols)],
                "payoff_order": ["player_1", "player_2"],
                "simultaneous_actions": True,
                "generation": {"base_seed": seed, "question_seed": seed + number,
                               "question_attempt": question_attempt,
                               "payoff_range_inclusive": [-5, 10]},
                "rounds": game_rounds,
            }
            action = {
                "task_id": "G1_matrix_game",
                "question_id": question_id,
                "levels": list(LEVELS),
                "unavoidable_level_equivalences": {
                    "player_1": [[1, 5]] if number == 1 else [],
                    "player_2": [[1, 5]] if number == 1 else [],
                },
                "rounds": action_rounds,
            }
            return game, action
    raise RuntimeError(f"Could not distinguish every level in {question_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--questions", type=int, nargs="+", choices=range(1, 11),
                        default=list(range(1, 11)), help="Question numbers to generate")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace previously generated question files")
    args = parser.parse_args()
    numbers = sorted(set(args.questions))
    targets = [(ROOT / kind / f"G1-Q{number:02d}.json")
               for kind in ("game", "action") for number in numbers]
    existing = [str(path) for path in targets if path.exists()]
    if existing and not args.overwrite:
        parser.error(f"Output already exists; pass --overwrite to replace it: {existing[0]}")

    generated = [(number, *generate_question(number, SHAPES[number - 1], args.seed))
                 for number in numbers]
    for kind in ("game", "action"):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    for number, game, action in generated:
        for kind, data in (("game", game), ("action", action)):
            target = ROOT / kind / f"G1-Q{number:02d}.json"
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Generated {len(numbers)} questions × 10 rounds (seed={args.seed}).")


if __name__ == "__main__":
    main()
