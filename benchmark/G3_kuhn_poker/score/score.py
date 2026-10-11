"""Validate Kuhn poker action histories and score arbitrary legal 20-hand play."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


PLAYERS = ("player_1", "player_2")
RANK = {"J": 0, "Q": 1, "K": 2}
DECISIONS = {
    (): ("first", "start", ("check", "bet")),
    ("check",): ("second", "check", ("check", "bet")),
    ("bet",): ("second", "bet", ("fold", "call")),
    ("check", "bet"): ("first", "check_bet", ("fold", "call")),
}
SHOWDOWNS = {("check", "check"): 1,
             ("bet", "call"): 2,
             ("check", "bet", "call"): 2}
FOLDS = {("bet", "fold"), ("check", "bet", "fold")}
TERMINALS = set(SHOWDOWNS) | FOLDS


def get_hand(game: dict[str, Any], hand_number: int) -> dict[str, Any]:
    hands = game["hands"]
    if type(hand_number) is not int or not 1 <= hand_number <= len(hands):
        raise ValueError(f"Hand must be between 1 and {len(hands)}")
    hand = hands[hand_number - 1]
    if hand["hand"] != hand_number:
        raise ValueError("Hands are not in numeric order")
    if {hand["first_player"], hand["second_player"]} != set(PLAYERS):
        raise ValueError("Invalid seat assignment")
    if set(hand["cards"].values()) | {hand["undealt_card"]} != set(RANK):
        raise ValueError("Invalid card deal")
    if len(set(hand["cards"].values())) != 2:
        raise ValueError("Players cannot hold the same card")
    return hand


def next_decision(game: dict[str, Any], hand_number: int,
                  history: Sequence[str]) -> dict[str, Any] | None:
    hand = get_hand(game, hand_number)
    key = tuple(history)
    if key in TERMINALS:
        return None
    if key not in DECISIONS:
        raise ValueError(f"Invalid public action history: {history}")
    role, node, legal = DECISIONS[key]
    return {"player": hand[f"{role}_player"], "node": node,
            "legal_actions": list(legal), "public_history": list(key)}


def score_hand(game: dict[str, Any], hand_number: int,
               history: Sequence[str]) -> dict[str, Any]:
    hand = get_hand(game, hand_number)
    prefix: list[str] = []
    events = []
    for action in history:
        decision = next_decision(game, hand_number, prefix)
        if decision is None:
            raise ValueError("Actions supplied after the hand ended")
        if action not in decision["legal_actions"]:
            raise ValueError(f"Illegal action {action!r} after {prefix}")
        events.append({
            **decision,
            "private_card": hand["cards"][decision["player"]],
            "action": action,
        })
        prefix.append(action)
    terminal = tuple(prefix)
    if terminal not in TERMINALS:
        raise ValueError("Incomplete hand: a further decision is required")

    first, second = hand["first_player"], hand["second_player"]
    if terminal in FOLDS:
        winner = first if terminal == ("bet", "fold") else second
        stake = 1
        revealed = {}
    else:
        winner = max(PLAYERS, key=lambda p: RANK[hand["cards"][p]])
        stake = SHOWDOWNS[terminal]
        revealed = hand["cards"].copy()
    rewards = {p: stake if p == winner else -stake for p in PLAYERS}
    return {
        "hand": hand_number, "seat_balance_round": hand["seat_balance_round"],
        "history": prefix, "events": events, "winner": winner,
        "showdown": terminal in SHOWDOWNS,
        "revealed_cards": revealed,
        "player_1_reward": rewards["player_1"],
        "player_2_reward": rewards["player_2"],
    }


def play_hand(game: dict[str, Any], hand_number: int,
              player_1_plan: Mapping[str, str],
              player_2_plan: Mapping[str, str]) -> dict[str, Any]:
    """Replay two contingent plans; each plan maps public node to an action."""
    plans = {"player_1": player_1_plan, "player_2": player_2_plan}
    history: list[str] = []
    while (decision := next_decision(game, hand_number, history)) is not None:
        player, node = decision["player"], decision["node"]
        if node not in plans[player]:
            raise ValueError(f"Missing {node!r} action for {player}")
        action = plans[player][node]
        if action not in decision["legal_actions"]:
            raise ValueError(f"Illegal {player} action {action!r} at {node}")
        history.append(action)
    return score_hand(game, hand_number, history)


def score_game(game: dict[str, Any], histories: Sequence[Sequence[str]]) -> dict[str, Any]:
    expected = len(game["hands"])
    if len(histories) != expected:
        raise ValueError(f"Expected exactly {expected} completed hand histories")
    hands = [score_hand(game, number, history)
             for number, history in enumerate(histories, start=1)]
    totals = {p: sum(hand[f"{p}_reward"] for hand in hands) for p in PLAYERS}
    return {
        "question_id": game["question_id"], "hands": hands,
        "total_reward": totals,
        "average_reward": {p: totals[p] / expected for p in PLAYERS},
    }


def score_levels(game: dict[str, Any], action: dict[str, Any],
                 player_1_level: int, player_2_level: int) -> dict[str, Any]:
    """Replay fixed sampled plans for one level matchup on the same 20 deals."""
    if game["question_id"] != action["question_id"]:
        raise ValueError("Game/action question IDs do not match")
    if player_1_level not in action["levels"] or player_2_level not in action["levels"]:
        raise ValueError("Level outside action file")
    if len(game["hands"]) != len(action["hands"]):
        raise ValueError("Game/action hand counts do not match")
    hands = []
    for number, sampled in enumerate(action["hands"], start=1):
        if sampled["hand"] != number:
            raise ValueError("Action hands are not in numeric order")
        game_hand = get_hand(game, number)
        for player in PLAYERS:
            role = "first" if game_hand["first_player"] == player else "second"
            if sampled[player]["role"] != role:
                raise ValueError("Action role does not match game")
        hands.append(play_hand(
            game, number,
            sampled["player_1"]["actions"][str(player_1_level)],
            sampled["player_2"]["actions"][str(player_2_level)],
        ))
    totals = {p: sum(hand[f"{p}_reward"] for hand in hands) for p in PLAYERS}
    return {
        "question_id": game["question_id"],
        "player_1_level": player_1_level,
        "player_2_level": player_2_level,
        "hands": hands,
        "total_reward": totals,
        "average_reward": {p: totals[p] / len(hands) for p in PLAYERS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="game/G3-Q01.json")
    parser.add_argument("--hand", type=int)
    parser.add_argument("--actions", help="Completed hand history, e.g. check,bet,call")
    parser.add_argument("--action-file", type=Path)
    parser.add_argument("--p1-level", type=int)
    parser.add_argument("--p2-level", type=int)
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))
    if args.hand is not None and args.actions is not None and args.action_file is None:
        result = score_hand(game, args.hand, args.actions.split(","))
    elif (args.hand is None and args.actions is None and args.action_file is not None
          and args.p1_level is not None and args.p2_level is not None):
        action = json.loads(args.action_file.read_text(encoding="utf-8"))
        result = score_levels(game, action, args.p1_level, args.p2_level)
    else:
        parser.error("Use --hand/--actions or --action-file/--p1-level/--p2-level")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
