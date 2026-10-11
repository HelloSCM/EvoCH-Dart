"""Generate the single ten-round, ten-player G7 benchmark question."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G7_beauty_contest"
QUESTION_ID = "G7-Q01"
POLICY_VERSION = "g7_level_k_mean_v1"
DEFAULT_SEED = 20261009
LEVELS = range(6)
SCHEDULE = (
    (0, 60, "2/3"),
    (0, 60, "5/4"),
    (0, 100, "4/5"),
    (0, 100, "5/4"),
    (20, 120, "2/3"),
    (20, 120, "4/3"),
    (20, 80, "4/5"),
    (20, 80, "6/5"),
    (0, 1000, "3/4"),
    (0, 1000, "6/5"),
)
MIXED_PROFILES = {
    "5*(1)+4*(2)": [1] * 5 + [2] * 4,
    "3*(2)+6*(3)": [2] * 3 + [3] * 6,
    "8*(3)+1*(4)": [3] * 8 + [4],
    "3*(1)+3*(2)+3*(3)": [1] * 3 + [2] * 3 + [3] * 3,
    "5*(2)+3*(3)+1*(4)": [2] * 5 + [3] * 3 + [4],
}
OPPONENT_LEVEL_PROFILES = {
    **{str(level): [level] * 9 for level in LEVELS},
    **MIXED_PROFILES,
}


def build_game() -> dict:
    return {
        "task_id": TASK_ID,
        "question_id": QUESTION_ID,
        "player_count": 10,
        "simultaneous_actions": True,
        "focal_player": "player_1",
        "opponent_count": 9,
        "rounds": [
            {"round": number, "range": [low, high], "p": p}
            for number, (low, high, p) in enumerate(SCHEDULE, start=1)
        ],
    }


def level0_support(low: int, high: int, p: Fraction) -> list[int]:
    if low < 0 or high < low or p <= 0:
        raise ValueError("Invalid G7 range or p")
    lower = max(Fraction(low), p * low)
    upper = min(Fraction(high), p * high)
    first = -(-lower.numerator // lower.denominator)
    last = upper.numerator // upper.denominator
    if first > last:
        raise ValueError("Level 0 has no legal integer action")
    return list(range(first, last + 1))


def sampled_action(seed: int, round_number: int, seat: int, level: int,
                   support: list[int]) -> int:
    key = f"{seed}:{round_number}:{seat}:{level}".encode("ascii")
    draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return support[random.Random(draw_seed).randrange(len(support))]


def nearest_integer_ties_up(value: Fraction) -> int:
    lower = value.numerator // value.denominator
    return lower + (value - lower >= Fraction(1, 2))


def derive_policies(low: int, high: int, p: Fraction) -> dict[str, dict]:
    base = level0_support(low, high, p)
    mean = Fraction(base[0] + base[-1], 2)
    policies = {
        "0": {"support": base, "probability_per_action": str(Fraction(1, len(base))),
              "mean": str(mean), "ideal_target": None}
    }
    previous_mean = mean
    for level in range(1, 6):
        ideal = p * previous_mean
        choice = min(high, max(low, nearest_integer_ties_up(ideal)))
        policies[str(level)] = {
            "support": [choice], "probability_per_action": "1",
            "mean": str(choice), "ideal_target": str(ideal),
        }
        previous_mean = Fraction(choice)
    return policies


def build_action(game: dict, seed: int = DEFAULT_SEED) -> dict:
    rounds = []
    for game_row in game["rounds"]:
        number = game_row["round"]
        low, high = game_row["range"]
        policies = derive_policies(low, high, Fraction(game_row["p"]))
        pure = {
            str(level): [sampled_action(seed, number, seat, level,
                                        policies[str(level)]["support"])
                         for seat in range(2, 11)]
            for level in LEVELS
        }
        mixed = {
            label: [pure[str(level)][seat - 2]
                    for seat, level in enumerate(levels, start=2)]
            for label, levels in MIXED_PROFILES.items()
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
        "level_rule": "L0 uniform on [L,U] intersect [pL,pU]; Lk rounds p times previous-level mean",
        "rounding_rule": "nearest_legal_integer_ties_up",
        "sampling": {"base_seed": seed, "algorithm": "sha256_seeded_python_random"},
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
        parser.error("G7-Q01 already exists; pass --overwrite to replace it")
    game = build_game()
    action = build_action(game, args.seed)
    write_json(game_path, game)
    write_json(action_path, action)
    print("Generated G7-Q01: ten rounds, six pure and five mixed profiles.")


if __name__ == "__main__":
    main()
