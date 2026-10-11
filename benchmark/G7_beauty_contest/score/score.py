"""Score arbitrary legal ten-player Beauty Contest actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


PLAYERS = tuple(f"player_{index}" for index in range(1, 11))


def get_round(game: dict[str, Any], round_number: int) -> dict[str, Any]:
    rounds = game["rounds"]
    if type(round_number) is not int or not 1 <= round_number <= len(rounds):
        raise ValueError(f"Round must be between 1 and {len(rounds)}")
    record = rounds[round_number - 1]
    if record["round"] != round_number:
        raise ValueError("Game rounds are not in numeric order")
    return record


def score_round(game: dict[str, Any], round_number: int,
                player_1_action: int, opponent_actions: Sequence[int]) -> dict[str, Any]:
    record = get_round(game, round_number)
    low, high = record["range"]
    if type(player_1_action) is not int or not low <= player_1_action <= high:
        raise ValueError(f"player_1 must choose an integer in [{low}, {high}]")
    if not isinstance(opponent_actions, (list, tuple)) or len(opponent_actions) != 9:
        raise ValueError("Exactly nine opponent actions are required")
    if any(type(value) is not int or not low <= value <= high
           for value in opponent_actions):
        raise ValueError(f"Every opponent must choose an integer in [{low}, {high}]")
    choices = (player_1_action, *opponent_actions)
    p = Fraction(record["p"])
    target = p * sum(choices) / 10
    distances = [abs(Fraction(value) - target) for value in choices]
    nearest = min(distances)
    winners = [player for player, distance in zip(PLAYERS, distances)
               if distance == nearest]
    share = Fraction(1, len(winners))
    reward_fractions = {player: str(share if player in winners else Fraction(0))
                        for player in PLAYERS}
    rewards = {player: float(Fraction(value))
               for player, value in reward_fractions.items()}
    return {
        "round": round_number,
        "actions": dict(zip(PLAYERS, choices)),
        "mean": str(Fraction(sum(choices), 10)),
        "target": str(target),
        "distances": dict(zip(PLAYERS, map(str, distances))),
        "winners": winners,
        "reward_fractions": reward_fractions,
        "rewards": rewards,
    }


def score_game(game: dict[str, Any], player_1_actions: Sequence[int],
               opponent_actions_by_round: Sequence[Sequence[int]]) -> dict[str, Any]:
    count = len(game["rounds"])
    if len(player_1_actions) != count or len(opponent_actions_by_round) != count:
        raise ValueError(f"Expected exactly {count} rounds of actions")
    rounds = [score_round(game, number, focal, opponents)
              for number, (focal, opponents) in enumerate(
                  zip(player_1_actions, opponent_actions_by_round), start=1)]
    exact_totals = {player: sum((Fraction(row["reward_fractions"][player])
                                 for row in rounds), Fraction(0))
                    for player in PLAYERS}
    return {
        "question_id": game["question_id"],
        "rounds": rounds,
        "total_reward": {player: float(value) for player, value in exact_totals.items()},
        "total_reward_exact": {player: str(value) for player, value in exact_totals.items()},
        "average_reward": {player: float(value / count)
                           for player, value in exact_totals.items()},
    }


def score_profile(game: dict[str, Any], action: dict[str, Any], profile: str,
                  player_1_actions: Sequence[int]) -> dict[str, Any]:
    if game["task_id"] != action["task_id"] or game["question_id"] != action["question_id"]:
        raise ValueError("Game/action identifiers do not match")
    if profile not in action["opponent_level_profiles"]:
        raise ValueError(f"Unknown opponent profile: {profile}")
    if len(game["rounds"]) != len(action["rounds"]):
        raise ValueError("Game/action round counts do not match")
    opponents = []
    for number, row in enumerate(action["rounds"], start=1):
        if row["round"] != number:
            raise ValueError("Action rounds are not in numeric order")
        opponents.append(row["player_1"]["actions"][profile])
    result = score_game(game, player_1_actions, opponents)
    result["profile"] = profile
    return result


def player_observation(game: dict[str, Any], round_number: int) -> dict[str, Any]:
    row = get_round(game, round_number)
    return {"question_id": game["question_id"], "round": round_number,
            "player": "player_1", "player_count": 10,
            "range": row["range"].copy(), "p": row["p"]}


def public_seat_map(action: dict[str, Any], profile: str) -> dict[str, str]:
    """Stable hidden permutation of internal opponent seats for one profile."""
    if profile not in action["opponent_level_profiles"]:
        raise ValueError(f"Unknown opponent profile: {profile}")
    key = f"{action['sampling']['base_seed']}:{profile}:public_seats".encode("utf-8")
    draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    aliases = list(PLAYERS[1:])
    random.Random(draw_seed).shuffle(aliases)
    return {"player_1": "player_1", **dict(zip(PLAYERS[1:], aliases))}


def player_feedback(scored_round: dict[str, Any],
                    seat_map: dict[str, str] | None = None) -> dict[str, Any]:
    if seat_map is None:
        seat_map = {player: player for player in PLAYERS}
    if seat_map.get("player_1") != "player_1" or set(seat_map) != set(PLAYERS) \
            or set(seat_map.values()) != set(PLAYERS):
        raise ValueError("seat_map must be a permutation that fixes player_1")
    internal_for_public = {public: internal for internal, public in seat_map.items()}
    return {"round": scored_round["round"],
            "actions": {public: scored_round["actions"][internal_for_public[public]]
                        for public in PLAYERS},
            "mean": scored_round["mean"], "target": scored_round["target"],
            "winners": [public for public in PLAYERS
                        if internal_for_public[public] in scored_round["winners"]],
            "rewards": {public: scored_round["rewards"][internal_for_public[public]]
                        for public in PLAYERS}}


def parse_integers(raw: str) -> list[int]:
    try:
        return [int(value.strip()) for value in raw.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Actions must be comma-separated integers") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--round", type=int)
    parser.add_argument("--p1", type=int)
    parser.add_argument("--opponents", type=parse_integers)
    parser.add_argument("--action-file", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--p1-sequence", type=parse_integers)
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))
    if (args.round is not None and args.p1 is not None and args.opponents is not None
            and args.action_file is None and args.profile is None
            and args.p1_sequence is None):
        result = score_round(game, args.round, args.p1, args.opponents)
    elif (args.round is None and args.p1 is None and args.opponents is None
          and args.action_file is not None and args.profile is not None
          and args.p1_sequence is not None):
        action = json.loads(args.action_file.read_text(encoding="utf-8"))
        result = score_profile(game, action, args.profile, args.p1_sequence)
    else:
        parser.error("Use --round/--p1/--opponents or "
                     "--action-file/--profile/--p1-sequence")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
