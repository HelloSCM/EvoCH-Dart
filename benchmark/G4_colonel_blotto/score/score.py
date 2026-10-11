"""Score arbitrary legal three- or four-battlefield Blotto allocations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


PLAYERS = ("player_1", "player_2")


def get_round(game: dict[str, Any], round_number: int) -> dict[str, Any]:
    rounds = game["rounds"]
    if type(round_number) is not int or not 1 <= round_number <= len(rounds):
        raise ValueError(f"Round must be between 1 and {len(rounds)}")
    record = rounds[round_number - 1]
    if record["round"] != round_number:
        raise ValueError("Game rounds are not in numeric order")
    return record


def validate_action(action: Sequence[int], resources: int,
                    battlefields: int, player: str) -> tuple[int, ...]:
    if not isinstance(action, (list, tuple)) or len(action) != battlefields:
        raise ValueError(f"{player} must submit {battlefields} allocations")
    if any(type(value) is not int or value < 0 for value in action):
        raise ValueError(f"{player} allocations must be nonnegative integers")
    if sum(action) != resources:
        raise ValueError(f"{player} must allocate exactly {resources} resources")
    return tuple(action)


def score_round(game: dict[str, Any], round_number: int,
                player_1_action: Sequence[int],
                player_2_action: Sequence[int]) -> dict[str, Any]:
    record = get_round(game, round_number)
    resources = record["resources_per_player"]
    battlefields = record["battlefield_count"]
    p1 = validate_action(player_1_action, resources, battlefields, "player_1")
    p2 = validate_action(player_2_action, resources, battlefields, "player_2")
    outcomes = []
    p1_wins = p2_wins = 0
    for index, (left, right) in enumerate(zip(p1, p2), start=1):
        winner = "player_1" if left > right else "player_2" if right > left else None
        p1_wins += winner == "player_1"
        p2_wins += winner == "player_2"
        outcomes.append({"battlefield": index, "player_1": left,
                         "player_2": right, "winner": winner})
    winner = ("player_1" if p1_wins > p2_wins else
              "player_2" if p2_wins > p1_wins else None)
    p1_reward = (winner == "player_1") - (winner == "player_2")
    return {
        "round": round_number,
        "resources_per_player": resources,
        "player_1_action": list(p1), "player_2_action": list(p2),
        "battlefields": outcomes,
        "battlefield_wins": {"player_1": p1_wins, "player_2": p2_wins},
        "winner": winner,
        "player_1_reward": p1_reward,
        "player_2_reward": -p1_reward,
    }


def score_game(game: dict[str, Any], player_1_actions: Sequence[Sequence[int]],
               player_2_actions: Sequence[Sequence[int]]) -> dict[str, Any]:
    expected = len(game["rounds"])
    if len(player_1_actions) != expected or len(player_2_actions) != expected:
        raise ValueError(f"Each player must provide exactly {expected} actions")
    rounds = [score_round(game, number, p1, p2)
              for number, (p1, p2) in enumerate(
                  zip(player_1_actions, player_2_actions), start=1)]
    totals = {player: sum(record[f"{player}_reward"] for record in rounds)
              for player in PLAYERS}
    return {
        "question_id": game["question_id"], "rounds": rounds,
        "total_reward": totals,
        "average_reward": {player: totals[player] / expected for player in PLAYERS},
    }


def score_levels(game: dict[str, Any], action: dict[str, Any],
                 player_1_level: int, player_2_level: int) -> dict[str, Any]:
    if game["question_id"] != action["question_id"]:
        raise ValueError("Game/action question IDs do not match")
    if (type(player_1_level) is not int or type(player_2_level) is not int
            or player_1_level not in action["levels"]
            or player_2_level not in action["levels"]):
        raise ValueError("Level outside action file")
    if len(game["rounds"]) != len(action["rounds"]):
        raise ValueError("Game/action round counts do not match")
    p1_actions, p2_actions = [], []
    for number, record in enumerate(action["rounds"], start=1):
        if record["round"] != number:
            raise ValueError("Action rounds are not in numeric order")
        p1_actions.append(record["player_1"]["actions"][str(player_1_level)])
        p2_actions.append(record["player_2"]["actions"][str(player_2_level)])
    result = score_game(game, p1_actions, p2_actions)
    result["player_1_level"] = player_1_level
    result["player_2_level"] = player_2_level
    return result


def parse_allocation(raw: str) -> list[int]:
    try:
        return [int(value.strip()) for value in raw.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Allocations must be comma-separated integers") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--round", type=int)
    parser.add_argument("--p1", type=parse_allocation)
    parser.add_argument("--p2", type=parse_allocation)
    parser.add_argument("--action-file", type=Path)
    parser.add_argument("--p1-level", type=int)
    parser.add_argument("--p2-level", type=int)
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))
    if (args.round is not None and args.p1 is not None and args.p2 is not None
            and args.action_file is None and args.p1_level is None and args.p2_level is None):
        result = score_round(game, args.round, args.p1, args.p2)
    elif (args.round is None and args.p1 is None and args.p2 is None
          and args.action_file is not None
          and args.p1_level is not None and args.p2_level is not None):
        action = json.loads(args.action_file.read_text(encoding="utf-8"))
        result = score_levels(game, action, args.p1_level, args.p2_level)
    else:
        parser.error("Use --round/--p1/--p2 or --action-file/--p1-level/--p2-level")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
