"""Materialize the fixed ten-round G2 game and both players' Level 0–5 actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
QUESTION_ID = "G2-Q01"
POLICY_VERSION = "g2_level_k_v1"
SCHEDULE = (
    (10, 25, 3),
    (12, 24, 2),
    (18, 25, 1),
    (9, 25, 2),
    (15, 24, 1),
    (21, 24, 1),
    (19, 25, 2),
    (16, 24, 2),
    (17, 25, 4),
    (19, 24, 5),
)
LEVELS = range(6)


def level_actions(low: int, high: int, gap: int) -> dict[str, int]:
    actions = [high]
    for _ in range(1, 6):
        candidate = actions[-1] - gap
        actions.append(candidate if candidate >= low else high)
    return {str(level): choice for level, choice in zip(LEVELS, actions)}


def build() -> tuple[dict, dict]:
    game_rounds, action_rounds = [], []
    for number, (low, high, gap) in enumerate(SCHEDULE, start=1):
        if not low < high or not 0 < gap <= high - low:
            raise ValueError(f"Invalid setting in round {number}")
        bonus = high - low + 10
        actions = level_actions(low, high, gap)
        game_rounds.append({
            "round": number,
            "range": [low, high],
            "d": gap,
            "bonus": bonus,
        })
        action_rounds.append({
            "round": number,
            "cycle_period": (high - low) // gap + 1,
            "player_1": {"actions": actions.copy()},
            "player_2": {"actions": actions.copy()},
        })
    game = {
        "task_id": "G2_gap_bonus_number_choice",
        "question_id": QUESTION_ID,
        "player_count": 2,
        "simultaneous_actions": True,
        "bonus_rule": "U-L+10",
        "rounds": game_rounds,
    }
    action = {
        "task_id": "G2_gap_bonus_number_choice",
        "question_id": QUESTION_ID,
        "policy_version": POLICY_VERSION,
        "levels": list(LEVELS),
        "rounds": action_rounds,
    }
    return game, action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing G2-Q01 files")
    args = parser.parse_args()
    game_path = ROOT / "game" / f"{QUESTION_ID}.json"
    action_path = ROOT / "action" / f"{QUESTION_ID}.json"
    if not args.overwrite and (game_path.exists() or action_path.exists()):
        parser.error("G2-Q01 already exists; pass --overwrite to replace it")
    game, action = build()
    for path, value in ((game_path, game), (action_path, action)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print("Generated G2-Q01: 10 rounds, Level 0–5 for both players.")


if __name__ == "__main__":
    main()
