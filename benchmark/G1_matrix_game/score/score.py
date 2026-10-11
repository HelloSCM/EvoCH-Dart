"""Score arbitrary legal actions against a G1 game's payoff matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def score_round(game: dict[str, Any], round_number: int,
                player_1_action: str, player_2_action: str) -> tuple[int, int]:
    if not 1 <= round_number <= len(game["rounds"]):
        raise ValueError(f"Round must be between 1 and {len(game['rounds'])}")
    try:
        row = game["player_1_actions"].index(player_1_action)
        col = game["player_2_actions"].index(player_2_action)
    except ValueError as exc:
        raise ValueError("An action is not legal for its player") from exc
    round_data = game["rounds"][round_number - 1]
    if round_data["round"] != round_number:
        raise ValueError("Game rounds are not in numeric order")
    p1_reward, p2_reward = round_data["payoff_matrix"][row][col]
    return p1_reward, p2_reward


def score_game(game: dict[str, Any], player_1_actions: Sequence[str],
               player_2_actions: Sequence[str]) -> dict[str, Any]:
    expected = len(game["rounds"])
    if len(player_1_actions) != expected or len(player_2_actions) != expected:
        raise ValueError(f"Each player must provide exactly {expected} actions")
    rounds = []
    for number, (p1_action, p2_action) in enumerate(
            zip(player_1_actions, player_2_actions), start=1):
        p1_reward, p2_reward = score_round(game, number, p1_action, p2_action)
        rounds.append({"round": number, "player_1_action": p1_action,
                       "player_2_action": p2_action,
                       "player_1_reward": p1_reward, "player_2_reward": p2_reward})
    p1_total = sum(result["player_1_reward"] for result in rounds)
    p2_total = sum(result["player_2_reward"] for result in rounds)
    return {
        "question_id": game["question_id"],
        "rounds": rounds,
        "total_reward": {"player_1": p1_total, "player_2": p2_total},
        "average_reward": {"player_1": p1_total / expected,
                           "player_2": p2_total / expected},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="A game/G1-Qxx.json file")
    parser.add_argument("--round", type=int)
    parser.add_argument("--p1", help="Player 1 action for a single round")
    parser.add_argument("--p2", help="Player 2 action for a single round")
    parser.add_argument("--p1-sequence", help="Comma-separated Player 1 actions")
    parser.add_argument("--p2-sequence", help="Comma-separated Player 2 actions")
    args = parser.parse_args()
    game = json.loads(args.game.read_text(encoding="utf-8"))

    if args.round is not None and args.p1 and args.p2 and not args.p1_sequence and not args.p2_sequence:
        p1_reward, p2_reward = score_round(game, args.round, args.p1, args.p2)
        result = {"question_id": game["question_id"], "round": args.round,
                  "player_1_reward": p1_reward, "player_2_reward": p2_reward}
    elif args.round is None and not args.p1 and not args.p2 and args.p1_sequence and args.p2_sequence:
        result = score_game(game, args.p1_sequence.split(","),
                            args.p2_sequence.split(","))
    else:
        parser.error("Use --round/--p1/--p2 or --p1-sequence/--p2-sequence")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
