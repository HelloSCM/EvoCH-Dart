"""Validate G1 game/action files and the scorer against every payoff cell."""

from __future__ import annotations

import argparse
import json
from itertools import combinations

from generate import LEVELS, ROOT, ROUNDS_PER_QUESTION, SHAPES, derive_actions
from score.score import score_round


def validate_question(number: int) -> None:
    question_id = f"G1-Q{number:02d}"
    game = json.loads((ROOT / "game" / f"{question_id}.json").read_text(encoding="utf-8"))
    action = json.loads((ROOT / "action" / f"{question_id}.json").read_text(encoding="utf-8"))
    rows, cols = SHAPES[number - 1]
    assert game["question_id"] == action["question_id"] == question_id
    assert game["setting"] == {"player_1_action_count": rows,
                               "player_2_action_count": cols}
    assert game["player_1_actions"] == [f"A{i}" for i in range(1, rows + 1)]
    assert game["player_2_actions"] == [f"B{i}" for i in range(1, cols + 1)]
    assert game["payoff_order"] == ["player_1", "player_2"]
    assert action["levels"] == list(LEVELS)
    expected_aliases = [[1, 5]] if number == 1 else []
    assert action["unavoidable_level_equivalences"] == {
        "player_1": expected_aliases, "player_2": expected_aliases}
    assert len(game["rounds"]) == len(action["rounds"]) == ROUNDS_PER_QUESTION

    seen_matrices = set()
    for round_number, (game_round, action_round) in enumerate(
            zip(game["rounds"], action["rounds"]), start=1):
        assert game_round["round"] == action_round["round"] == round_number
        assert game_round["shape"] == [rows, cols]
        matrix = game_round["payoff_matrix"]
        assert len(matrix) == rows and all(len(row) == cols for row in matrix)
        pairs = [tuple(cell) for row in matrix for cell in row]
        assert all(len(cell) == 2 and all(type(value) is int and -5 <= value <= 10
                                          for value in cell) for cell in pairs)
        assert len(set(pairs)) == rows * cols
        assert len({sum(cell) for cell in pairs}) > 1
        assert game_round["checks"] == {"general_sum": True,
                                         "distinct_payoff_pairs": True}
        matrix_key = tuple(pairs)
        assert matrix_key not in seen_matrices
        seen_matrices.add(matrix_key)
        calculated = derive_actions(matrix)
        assert calculated is not None
        assert action_round["player_1"] == calculated["player_1"]
        assert action_round["player_2"] == calculated["player_2"]
        for p1_index, p1_name in enumerate(game["player_1_actions"]):
            for p2_index, p2_name in enumerate(game["player_2_actions"]):
                assert score_round(game, round_number, p1_name, p2_name) == tuple(
                    matrix[p1_index][p2_index])

    for player in ("player_1", "player_2"):
        signatures = {level: tuple(record[player]["actions"][str(level)]
                                   for record in action["rounds"])
                      for level in LEVELS}
        for left, right in combinations(LEVELS, 2):
            expected_same = number == 1 and (left, right) == (1, 5)
            assert (signatures[left] == signatures[right]) == expected_same, (
                f"{question_id}: unexpected {player} equivalence for levels {left}/{right}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, nargs="+", choices=range(1, 11),
                        default=list(range(1, 11)))
    args = parser.parse_args()
    for number in sorted(set(args.questions)):
        validate_question(number)
    print(f"Validated {len(set(args.questions))} G1 questions.")


if __name__ == "__main__":
    main()
