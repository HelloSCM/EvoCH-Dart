"""Score arbitrary legal bids in the two-player private-value auction."""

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


def validate_bid(bid: int, private_value: int, player: str) -> int:
    if type(bid) is not int or not 0 <= bid < private_value:
        raise ValueError(f"{player} must bid an integer from 0 to {private_value - 1}")
    return bid


def score_round(game: dict[str, Any], round_number: int,
                player_1_action: int, player_2_action: int) -> dict[str, Any]:
    record = get_round(game, round_number)
    values = record["private_values"]
    bids = {
        "player_1": validate_bid(player_1_action, values["player_1"], "player_1"),
        "player_2": validate_bid(player_2_action, values["player_2"], "player_2"),
    }
    highest_bid = max(bids.values())
    winners = [player for player in PLAYERS if bids[player] == highest_bid]
    share = 1 / len(winners)
    item_shares = {player: share if player in winners else 0.0 for player in PLAYERS}
    payments = {player: bids[player] * item_shares[player] for player in PLAYERS}
    rewards = {player: values[player] * item_shares[player] - payments[player]
               for player in PLAYERS}
    return {
        "round": round_number,
        "private_values": values.copy(),
        "bids": bids,
        "highest_bid": highest_bid,
        "tie": len(winners) == 2,
        "winners": winners,
        "item_shares": item_shares,
        "payments": payments,
        "player_1_reward": rewards["player_1"],
        "player_2_reward": rewards["player_2"],
    }


def player_observation(game: dict[str, Any], round_number: int,
                       player: str) -> dict[str, Any]:
    """Current-round input for one player; never includes the other private value."""
    if player not in PLAYERS:
        raise ValueError("Unknown player")
    record = get_round(game, round_number)
    return {
        "question_id": game["question_id"],
        "round": round_number, "player": player,
        "value_limit": game["setting"]["value_limit"],
        "private_value": record["private_values"][player],
        "legal_bid_range": record["legal_bid_ranges"][player].copy(),
        "bid_rule": game["bid_rule"], "tie_rule": game["tie_rule"],
    }


def player_feedback(scored_round: dict[str, Any], player: str) -> dict[str, Any]:
    """Post-round public outcome plus only this player's own payoff."""
    if player not in PLAYERS:
        raise ValueError("Unknown player")
    return {
        "round": scored_round["round"], "player": player,
        "bids": scored_round["bids"].copy(),
        "highest_bid": scored_round["highest_bid"],
        "tie": scored_round["tie"],
        "winners": scored_round["winners"].copy(),
        "item_shares": scored_round["item_shares"].copy(),
        "own_payment": scored_round["payments"][player],
        "own_reward": scored_round[f"{player}_reward"],
    }


def score_game(game: dict[str, Any], player_1_actions: Sequence[int],
               player_2_actions: Sequence[int]) -> dict[str, Any]:
    expected = len(game["rounds"])
    if len(player_1_actions) != expected or len(player_2_actions) != expected:
        raise ValueError(f"Each player must provide exactly {expected} bids")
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
    if game["task_id"] != action["task_id"] or game["question_id"] != action["question_id"]:
        raise ValueError("Game/action task IDs or question IDs do not match")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--round", type=int)
    parser.add_argument("--p1", type=int)
    parser.add_argument("--p2", type=int)
    parser.add_argument("--action-file", type=Path)
    parser.add_argument("--p1-level", type=int)
    parser.add_argument("--p2-level", type=int)
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))
    if (args.round is not None and args.p1 is not None and args.p2 is not None
            and args.action_file is None and args.p1_level is None
            and args.p2_level is None):
        result = score_round(game, args.round, args.p1, args.p2)
    elif (args.round is None and args.p1 is None and args.p2 is None
          and args.action_file is not None and args.p1_level is not None
          and args.p2_level is not None):
        action = json.loads(args.action_file.read_text(encoding="utf-8"))
        result = score_levels(game, action, args.p1_level, args.p2_level)
    else:
        parser.error("Use --round/--p1/--p2 or --action-file/--p1-level/--p2-level")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
