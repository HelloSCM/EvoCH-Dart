"""Generate five paired 15-round Blotto settings for three and four battlefields."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G4_colonel_blotto"
POLICY_VERSION = "g4_level_k_v2"
VARIANTS = {3: (4, 6, 8), 4: (6, 7, 8)}
DEFAULT_BASE_SEEDS = {3: 20261010, 4: 20261009}
GROUPS = range(1, 6)
LEVELS = range(6)
ROUNDS_PER_RESOURCE = 5


def question_id(battlefields: int, group: int) -> str:
    if battlefields not in VARIANTS or group not in GROUPS:
        raise ValueError("Unknown G4 variant or group")
    return f"G4-{battlefields}F-Q{group:02d}"


def allocations(resources: int, battlefields: int) -> tuple[tuple[int, ...], ...]:
    """All ordered, nonnegative integer allocations summing to resources."""
    if battlefields == 1:
        return ((resources,),)
    return tuple((first, *rest)
                 for first in range(resources + 1)
                 for rest in allocations(resources - first, battlefields - 1))


def reward(own: tuple[int, ...], opponent: tuple[int, ...]) -> int:
    wins = sum(a > b for a, b in zip(own, opponent))
    losses = sum(a < b for a, b in zip(own, opponent))
    return (wins > losses) - (wins < losses)


def derive_policies(resources: int, battlefields: int) -> dict[int, dict]:
    moves = allocations(resources, battlefields)
    support = tuple(move for move in moves if max(move) - min(move) <= 1)
    policies = {}
    for level in LEVELS:
        if level:
            previous = support
            totals = {move: sum(reward(move, opp) for opp in previous) for move in moves}
            best_total = max(totals.values())
            support = tuple(move for move in moves if totals[move] == best_total)
            expected = str(Fraction(best_total, len(previous)))
        else:
            expected = None
        policies[level] = {
            "support": [list(move) for move in support],
            "probability_per_action": str(Fraction(1, len(support))),
            "best_expected_reward_against_previous_level": expected,
        }
    return policies


def sampled_action(group_seed: int, round_number: int, player: str, level: int,
                   support: list[list[int]]) -> list[int]:
    key = f"{group_seed}:{round_number}:{player}:{level}".encode("ascii")
    draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return support[random.Random(draw_seed).randrange(len(support))].copy()


def build(battlefields: int, group: int, base_seed: int | None = None) -> tuple[dict, dict]:
    current_id = question_id(battlefields, group)
    if base_seed is None:
        base_seed = DEFAULT_BASE_SEEDS[battlefields]
    schedule = VARIANTS[battlefields]
    group_seed = base_seed + 100 * battlefields + group
    policies = {str(resources): derive_policies(resources, battlefields)
                for resources in schedule}
    game_rounds, action_rounds = [], []
    for round_number in range(1, len(schedule) * ROUNDS_PER_RESOURCE + 1):
        resources = schedule[(round_number - 1) // ROUNDS_PER_RESOURCE]
        game_rounds.append({
            "round": round_number,
            "resources_per_player": resources,
            "battlefield_count": battlefields,
        })
        sampled = {"round": round_number}
        for player in ("player_1", "player_2"):
            sampled[player] = {
                "actions": {str(level): sampled_action(
                    group_seed, round_number, player, level,
                    policies[str(resources)][level]["support"])
                    for level in LEVELS},
            }
        action_rounds.append(sampled)
    game = {
        "task_id": TASK_ID, "question_id": current_id,
        "group": group, "variant": f"{battlefields}_battlefields",
        "player_count": 2, "simultaneous_actions": True,
        "battlefield_count": battlefields,
        "resource_schedule": list(schedule),
        "rounds_per_resource": ROUNDS_PER_RESOURCE,
        "rounds": game_rounds,
    }
    action = {
        "task_id": TASK_ID, "question_id": current_id,
        "policy_version": POLICY_VERSION,
        "levels": list(LEVELS),
        "sampling": {"base_seed": base_seed, "group_seed": group_seed},
        "policies": {resources: {str(level): policy
                                 for level, policy in by_level.items()}
                     for resources, by_level in policies.items()},
        "rounds": action_rounds,
    }
    return game, action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the variant-specific default sampling seed")
    parser.add_argument("--battlefields", type=int, nargs="+", choices=VARIANTS,
                        default=list(VARIANTS), help="Variants to generate")
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS), help="Group IDs to generate")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    variants = sorted(set(args.battlefields))
    groups = sorted(set(args.groups))
    targets = [(ROOT / kind / f"{question_id(fields, group)}.json")
               for kind in ("game", "action")
               for fields in variants for group in groups]
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite:
        parser.error(f"Output exists; pass --overwrite to replace it: {existing[0]}")

    generated = [(fields, group, *build(fields, group, args.seed))
                 for fields in variants for group in groups]
    for kind in ("game", "action"):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    for fields, group, game, action in generated:
        for kind, data in (("game", game), ("action", action)):
            target = ROOT / kind / f"{question_id(fields, group)}.json"
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Generated {len(generated)} G4 settings × 15 rounds "
          f"({len(variants)} variants × {len(groups)} groups).")


if __name__ == "__main__":
    main()
