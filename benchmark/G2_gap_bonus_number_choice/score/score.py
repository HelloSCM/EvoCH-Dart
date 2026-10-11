"""Score arbitrary legal G2 actions, including base and gap-bonus components."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def score_round(game: dict[str, Any], round_number: int,
                player_1_action: int, player_2_action: int) -> dict[str, Any]:
    rounds = game["rounds"]
    if type(round_number) is not int or not 1 <= round_number <= len(rounds):
        raise ValueError(f"Round must be between 1 and {len(rounds)}")
    record = rounds[round_number - 1]
    if record["round"] != round_number:
        raise ValueError("Game rounds are not in numeric order")
    low, high = record["range"]
    for player, choice in (("player_1", player_1_action),
                           ("player_2", player_2_action)):
        if type(choice) is not int or not low <= choice <= high:
            raise ValueError(f"{player} must choose an integer in [{low}, {high}]")

    gap, bonus = record["d"], record["bonus"]
    p1_bonus = player_1_action == player_2_action - gap
    p2_bonus = player_2_action == player_1_action - gap

    def result(choice: int, earned: bool) -> dict[str, int | bool]:
        bonus_reward = bonus if earned else 0
        return {"action": choice, "base_reward": choice,
                "bonus_earned": earned, "bonus_reward": bonus_reward,
                "total_reward": choice + bonus_reward}

    return {
        "round": round_number,
        "player_1": result(player_1_action, p1_bonus),
        "player_2": result(player_2_action, p2_bonus),
    }


def score_game(game: dict[str, Any], player_1_actions: Sequence[int],
               player_2_actions: Sequence[int]) -> dict[str, Any]:
    expected = len(game["rounds"])
    if len(player_1_actions) != expected or len(player_2_actions) != expected:
        raise ValueError(f"Each player must provide exactly {expected} actions")
    results = [score_round(game, number, p1, p2)
               for number, (p1, p2) in enumerate(
                   zip(player_1_actions, player_2_actions), start=1)]
    totals = {player: sum(result[player]["total_reward"] for result in results)
              for player in ("player_1", "player_2")}
    return {
        "question_id": game["question_id"],
        "rounds": results,
        "total_reward": totals,
        "average_reward": {player: total / expected for player, total in totals.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="game/G2-Q01.json")
    parser.add_argument("--round", type=int)
    parser.add_argument("--p1", type=int)
    parser.add_argument("--p2", type=int)
    parser.add_argument("--p1-sequence", help="Comma-separated Player 1 integers")
    parser.add_argument("--p2-sequence", help="Comma-separated Player 2 integers")
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))

    if (args.round is not None and args.p1 is not None and args.p2 is not None
            and args.p1_sequence is None and args.p2_sequence is None):
        output = score_round(game, args.round, args.p1, args.p2)
    elif (args.round is None and args.p1 is None and args.p2 is None
          and args.p1_sequence is not None and args.p2_sequence is not None):
        try:
            p1_choices = [int(value.strip()) for value in args.p1_sequence.split(",")]
            p2_choices = [int(value.strip()) for value in args.p2_sequence.split(",")]
        except ValueError as exc:
            parser.error(f"Sequences must contain integers: {exc}")
        output = score_game(game, p1_choices, p2_choices)
    else:
        parser.error("Use --round/--p1/--p2 or --p1-sequence/--p2-sequence")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
