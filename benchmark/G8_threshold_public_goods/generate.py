"""Generate the single ten-round G8 game and its Level 0–5 opponent profiles."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G8_threshold_public_goods"
QUESTION_ID = "G8-Q01"
POLICY_VERSION = "g8_level_k_threshold_share_v2"
DEFAULT_SEED = 20261009
PLAYER_COUNT = 4
LEVELS = range(6)
SCHEDULE = (
    (2, 3), (3, 5), (2, 4), (3, 6), (4, 7),
    (2, 5), (3, 7), (4, 8), (3, 8), (4, 9),
)
MIXED_PROFILES = {
    "2*(1)+1*(2)": [1, 1, 2],
    "1*(2)+2*(3)": [2, 3, 3],
    "2*(3)+1*(4)": [3, 3, 4],
    "1*(1)+1*(2)+1*(3)": [1, 2, 3],
    "1*(2)+1*(3)+1*(4)": [2, 3, 4],
}
OPPONENT_LEVEL_PROFILES = {
    **{str(level): [level] * 3 for level in LEVELS},
    **MIXED_PROFILES,
}


def build_game() -> dict:
    return {
        "task_id": TASK_ID,
        "question_id": QUESTION_ID,
        "player_count": PLAYER_COUNT,
        "opponent_count": PLAYER_COUNT - 1,
        "focal_player": "player_1",
        "simultaneous_actions": True,
        "public_reward": 6,
        "unit_contribution_cost": 1,
        "rounds": [
            {"round": number, "contribution_range": [0, upper],
             "threshold": threshold}
            for number, (upper, threshold) in enumerate(SCHEDULE, start=1)
        ],
    }


def level_zero_action(upper: int, threshold: int) -> int:
    """Round T / 4 to the nearest integer, sending exact halves downward."""
    whole, remainder = divmod(threshold, PLAYER_COUNT)
    contribution = whole + (2 * remainder > PLAYER_COUNT)
    if not 0 <= contribution <= upper:
        raise ValueError("The rounded threshold share is not a legal contribution")
    return contribution


def derive_policies(upper: int, threshold: int) -> dict[str, dict]:
    """Exact best responses to three previous-level opponents."""
    support = [level_zero_action(upper, threshold)]
    policies = {}
    for level in LEVELS:
        if level == 0:
            values = None
            best = None
        else:
            sums = Counter(sum(choices) for choices in product(support, repeat=3))
            denominator = len(support) ** 3
            values = {
                str(contribution): Fraction(
                    6 * sum(count for opponent_sum, count in sums.items()
                            if opponent_sum + contribution >= threshold),
                    denominator) - contribution
                for contribution in range(upper + 1)
            }
            best = max(values.values())
            support = [contribution for contribution in range(upper + 1)
                       if values[str(contribution)] == best]
        policies[str(level)] = {
            "support": support.copy(),
            "probability_per_action": str(Fraction(1, len(support))),
            "expected_reward_by_action": (
                {choice: str(value) for choice, value in values.items()}
                if values is not None else None),
            "best_expected_reward_against_previous_level": (
                str(best) if best is not None else None),
        }
    return policies


def build_action(game: dict, seed: int = DEFAULT_SEED) -> dict:
    rounds = []
    for game_row in game["rounds"]:
        number = game_row["round"]
        policies = derive_policies(game_row["contribution_range"][1],
                                   game_row["threshold"])
        pure = {}
        for level in LEVELS:
            support = policies[str(level)]["support"]
            if len(support) != 1:
                raise ValueError("G8's current schedule must have deterministic actions")
            pure[str(level)] = [support[0]] * (PLAYER_COUNT - 1)
        mixed = {
            label: [pure[str(level)][seat - 2]
                    for seat, level in enumerate(profile, start=2)]
            for label, profile in MIXED_PROFILES.items()
        }
        rounds.append({
            "round": number,
            "policies": policies,
            "player_1": {"actions": {**pure, **mixed}},
        })
    return {
        "task_id": TASK_ID,
        "question_id": QUESTION_ID,
        "policy_version": POLICY_VERSION,
        "levels": list(LEVELS),
        "best_response_model": "level_k_previous_level_three_deterministic_opponents",
        "public_seat_permutation": {
            "base_seed": seed, "algorithm": "sha256_seeded_python_random"},
        "opponent_level_profiles": OPPONENT_LEVEL_PROFILES,
        "rounds": rounds,
    }


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    game_path = ROOT / "game" / f"{QUESTION_ID}.json"
    action_path = ROOT / "action" / f"{QUESTION_ID}.json"
    if not args.overwrite and (game_path.exists() or action_path.exists()):
        parser.error("G8-Q01 already exists; pass --overwrite to replace it")
    game = build_game()
    action = build_action(game, args.seed)
    write_json(game_path, game)
    write_json(action_path, action)
    print("Generated G8-Q01: ten rounds, six pure and five mixed profiles.")


if __name__ == "__main__":
    main()
