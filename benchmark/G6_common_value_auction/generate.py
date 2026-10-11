"""Generate reproducible common-value auctions and exact level-k bid policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G6_common_value_auction"
POLICY_VERSION = "g6_level_k_v1"
VALUE_RANGE = (20, 90)
ERROR_RANGE = (-10, 10)
SIGNAL_RANGE = (VALUE_RANGE[0] + ERROR_RANGE[0],
                VALUE_RANGE[1] + ERROR_RANGE[1])
BID_RANGE = (0, 100)
GROUPS = range(1, 11)
LEVELS = range(6)
ROUNDS_PER_QUESTION = 10
DEFAULT_SEED = 20261015
PLAYERS = ("player_1", "player_2")


def question_id(group: int) -> str:
    if group not in GROUPS:
        raise ValueError("Unknown G6 group")
    return f"G6-Q{group:02d}"


def draw_seed(group_seed: int, kind: str, round_number: int, player: str) -> int:
    key = f"{group_seed}:{kind}:{round_number}:{player}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def sample_value(group_seed: int, round_number: int) -> int:
    return random.Random(draw_seed(group_seed, "value", round_number, "common")).randint(
        *VALUE_RANGE)


def sample_error(group_seed: int, round_number: int, player: str) -> int:
    return random.Random(draw_seed(group_seed, "error", round_number, player)).randint(
        *ERROR_RANGE)


def possible_values(signal: int) -> range:
    if type(signal) is not int or not SIGNAL_RANGE[0] <= signal <= SIGNAL_RANGE[1]:
        raise ValueError("Signal outside possible range")
    return range(max(VALUE_RANGE[0], signal - ERROR_RANGE[1]),
                 min(VALUE_RANGE[1], signal - ERROR_RANGE[0]) + 1)


@lru_cache(maxsize=1)
def derive_policies() -> dict[int, dict[int, dict]]:
    """Exact expected utility; all (V, opponent signal) pairs have equal weight."""
    policies = {signal: {0: {
        "support": [signal],
        "probability_per_action": "1",
        "best_expected_reward_against_previous_level": None,
    }} for signal in range(SIGNAL_RANGE[0], SIGNAL_RANGE[1] + 1)}

    for level in range(1, max(LEVELS) + 1):
        for signal in policies:
            values = possible_values(signal)
            # Each compatible V is equally likely conditional on our signal;
            # conditional on V, each opponent signal is equally likely.
            best_bid, best_numerator = BID_RANGE[0], None
            numerators = [0] * (BID_RANGE[1] + 1)
            for value in values:
                opponent_bid_counts = [0] * (BID_RANGE[1] + 1)
                for opponent_signal in range(value + ERROR_RANGE[0],
                                             value + ERROR_RANGE[1] + 1):
                    opponent_bid = policies[opponent_signal][level - 1]["support"][0]
                    opponent_bid_counts[opponent_bid] += 1
                lower_count = 0
                for bid in range(BID_RANGE[0], BID_RANGE[1] + 1):
                    numerators[bid] += (value - bid) * (
                        2 * lower_count + opponent_bid_counts[bid])
                    lower_count += opponent_bid_counts[bid]
            for bid, numerator in enumerate(numerators):
                if best_numerator is None or numerator > best_numerator:
                    best_bid, best_numerator = bid, numerator
            denominator = 2 * len(values) * (ERROR_RANGE[1] - ERROR_RANGE[0] + 1)
            policies[signal][level] = {
                "support": [best_bid],
                "probability_per_action": "1",
                "best_expected_reward_against_previous_level": str(Fraction(
                    best_numerator, denominator)),
            }
    return policies


def build(group: int, base_seed: int | None = None) -> tuple[dict, dict]:
    current_id = question_id(group)
    if base_seed is None:
        base_seed = DEFAULT_SEED
    group_seed = base_seed + 6000 + group
    policies = derive_policies()
    game_rounds, action_rounds = [], []

    for round_number in range(1, ROUNDS_PER_QUESTION + 1):
        value = sample_value(group_seed, round_number)
        errors = {player: sample_error(group_seed, round_number, player)
                  for player in PLAYERS}
        signals = {player: value + errors[player] for player in PLAYERS}
        game_rounds.append({
            "round": round_number,
            "true_value": value,
            "errors": errors,
            "private_signals": signals,
        })
        action_round = {"round": round_number}
        for player in PLAYERS:
            signal = signals[player]
            action_round[player] = {"actions": {
                str(level): policies[signal][level]["support"][0]
                for level in LEVELS
            }}
        action_rounds.append(action_round)

    game = {
        "task_id": TASK_ID, "question_id": current_id,
        "setting": {
            "value_range": list(VALUE_RANGE), "error_range": list(ERROR_RANGE),
            "signal_range": list(SIGNAL_RANGE), "bid_range": list(BID_RANGE),
        },
        "player_count": 2, "simultaneous_actions": True,
        "bid_rule": "integer 0 <= bid <= 100, independent of private signal",
        "tie_rule": "split item equally and pay half of own bid",
        "generation": {"base_seed": base_seed, "group_seed": group_seed},
        "rounds": game_rounds,
    }
    action = {
        "task_id": TASK_ID, "question_id": current_id,
        "policy_version": POLICY_VERSION, "levels": list(LEVELS),
        "sampling": {"base_seed": base_seed, "group_seed": group_seed},
        "policies": {str(signal): {str(level): policy
                                  for level, policy in by_level.items()}
                     for signal, by_level in policies.items()},
        "rounds": action_rounds,
    }
    return game, action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the common default seed")
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    groups = sorted(set(args.groups))
    targets = [ROOT / kind / f"{question_id(group)}.json"
               for kind in ("game", "action") for group in groups]
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite:
        parser.error(f"Output exists; pass --overwrite to replace it: {existing[0]}")

    generated = [(group, *build(group, args.seed)) for group in groups]
    for kind in ("game", "action"):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    for group, game, action in generated:
        for kind, data in (("game", game), ("action", action)):
            target = ROOT / kind / f"{question_id(group)}.json"
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Generated {len(generated)} G6 settings × {ROUNDS_PER_QUESTION} rounds.")


if __name__ == "__main__":
    main()
