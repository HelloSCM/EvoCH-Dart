"""Generate paired ten-round private-value auction games and level-k actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G5_private_value_auction"
POLICY_VERSION = "g5_level_k_v1"
VALUE_LIMITS = (10, 20)
GROUPS = range(1, 6)
LEVELS = range(6)
ROUNDS_PER_QUESTION = 10
DEFAULT_SEED = 20261015
PLAYERS = ("player_1", "player_2")


def question_id(value_limit: int, group: int) -> str:
    if value_limit not in VALUE_LIMITS or group not in GROUPS:
        raise ValueError("Unknown G5 value limit or group")
    return f"G5-K{value_limit}-Q{group:02d}"


def draw_seed(group_seed: int, kind: str, round_number: int, player: str) -> int:
    key = f"{group_seed}:{kind}:{round_number}:{player}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def sample_value(group_seed: int, round_number: int,
                 player: str, value_limit: int) -> int:
    return random.Random(draw_seed(group_seed, "value", round_number, player)).randrange(
        1, value_limit + 1)


def sample_level_0(group_seed: int, round_number: int,
                   player: str, private_value: int) -> int:
    return random.Random(draw_seed(group_seed, "level_0", round_number, player)).randrange(
        private_value)


def opponent_bid_distribution(policies: dict[int, dict[int, dict]],
                              previous_level: int, value_limit: int) -> list[Fraction]:
    distribution = [Fraction(0) for _ in range(value_limit)]
    for opponent_value in range(1, value_limit + 1):
        policy = policies[opponent_value][previous_level]
        probability = Fraction(policy["probability_per_action"]) / value_limit
        for bid in policy["support"]:
            distribution[bid] += probability
    assert sum(distribution) == 1
    return distribution


def derive_policies(value_limit: int) -> dict[int, dict[int, dict]]:
    if value_limit < 1:
        raise ValueError("Value limit must be positive")
    policies = {value: {0: {
        "support": list(range(value)),
        "probability_per_action": str(Fraction(1, value)),
        "best_expected_reward_against_previous_level": None,
    }} for value in range(1, value_limit + 1)}

    for level in range(1, max(LEVELS) + 1):
        opponent_bids = opponent_bid_distribution(policies, level - 1, value_limit)
        for value in range(1, value_limit + 1):
            lower_probability = Fraction(0)
            best_bid, best_reward = 0, None
            for bid in range(value):
                win_share = lower_probability + opponent_bids[bid] / 2
                expected_reward = (value - bid) * win_share
                if best_reward is None or expected_reward > best_reward:
                    best_bid, best_reward = bid, expected_reward
                lower_probability += opponent_bids[bid]
            policies[value][level] = {
                "support": [best_bid],
                "probability_per_action": "1",
                "best_expected_reward_against_previous_level": str(best_reward),
            }
    return policies


def build(value_limit: int, group: int,
          base_seed: int | None = None) -> tuple[dict, dict]:
    current_id = question_id(value_limit, group)
    if base_seed is None:
        base_seed = DEFAULT_SEED
    group_seed = base_seed + 100 * value_limit + group
    policies = derive_policies(value_limit)
    game_rounds, action_rounds = [], []

    for round_number in range(1, ROUNDS_PER_QUESTION + 1):
        values = {player: sample_value(group_seed, round_number, player, value_limit)
                  for player in PLAYERS}
        game_rounds.append({
            "round": round_number,
            "private_values": values,
            "legal_bid_ranges": {player: [0, values[player] - 1] for player in PLAYERS},
        })
        action_round = {"round": round_number}
        for player in PLAYERS:
            value = values[player]
            action_round[player] = {"actions": {
                str(level): (sample_level_0(group_seed, round_number, player, value)
                             if level == 0 else policies[value][level]["support"][0])
                for level in LEVELS
            }}
        action_rounds.append(action_round)

    game = {
        "task_id": TASK_ID, "question_id": current_id,
        "setting": {"value_limit": value_limit, "value_range": [1, value_limit]},
        "player_count": 2, "simultaneous_actions": True,
        "bid_rule": "integer 0 <= bid < own private value",
        "tie_rule": "split item equally and pay half of own bid",
        "generation": {"base_seed": base_seed, "group_seed": group_seed},
        "rounds": game_rounds,
    }
    action = {
        "task_id": TASK_ID, "question_id": current_id,
        "policy_version": POLICY_VERSION, "levels": list(LEVELS),
        "sampling": {"base_seed": base_seed, "group_seed": group_seed},
        "policies": {str(value): {str(level): policy
                                 for level, policy in by_level.items()}
                     for value, by_level in policies.items()},
        "rounds": action_rounds,
    }
    return game, action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the common default seed")
    parser.add_argument("--k", type=int, nargs="+", choices=VALUE_LIMITS,
                        default=list(VALUE_LIMITS), help="Private-value upper limits")
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    limits, groups = sorted(set(args.k)), sorted(set(args.groups))
    targets = [ROOT / kind / f"{question_id(limit, group)}.json"
               for kind in ("game", "action") for limit in limits for group in groups]
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite:
        parser.error(f"Output exists; pass --overwrite to replace it: {existing[0]}")

    generated = [(limit, group, *build(limit, group, args.seed))
                 for limit in limits for group in groups]
    for kind in ("game", "action"):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    for limit, group, game, action in generated:
        for kind, data in (("game", game), ("action", action)):
            target = ROOT / kind / f"{question_id(limit, group)}.json"
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Generated {len(generated)} G5 settings × {ROUNDS_PER_QUESTION} rounds "
          f"(K={limits}, groups={groups}).")


if __name__ == "__main__":
    main()
