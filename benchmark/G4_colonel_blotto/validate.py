"""Validate all G4 policies, sampled actions, payoff cells, and 36 matchups."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import product
from math import comb

from generate import (GROUPS, LEVELS, POLICY_VERSION, ROOT, ROUNDS_PER_RESOURCE,
                      TASK_ID, VARIANTS, build, question_id, sampled_action)
from score.score import score_game, score_levels, score_round


def reference_allocations(resources: int, battlefields: int) -> list[tuple[int, ...]]:
    return [allocation for allocation in product(range(resources + 1), repeat=battlefields)
            if sum(allocation) == resources]


def validate_variant(battlefields: int, groups: list[int]) -> None:
    schedule = VARIANTS[battlefields]
    reference = {}
    sampled_by_group = []

    for group in groups:
        current_id = question_id(battlefields, group)
        game = json.loads((ROOT / "game" / f"{current_id}.json").read_text(encoding="utf-8"))
        action = json.loads((ROOT / "action" / f"{current_id}.json").read_text(encoding="utf-8"))
        assert game["question_id"] == action["question_id"] == current_id
        assert game["task_id"] == action["task_id"] == TASK_ID
        assert game["group"] == group and game["battlefield_count"] == battlefields
        assert game["resource_schedule"] == list(schedule)
        assert game["rounds_per_resource"] == ROUNDS_PER_RESOURCE
        assert game["player_count"] == 2 and game["simultaneous_actions"] is True
        assert action["policy_version"] == POLICY_VERSION
        assert action["levels"] == list(LEVELS)
        assert len(game["rounds"]) == len(action["rounds"]) == 15
        assert action["sampling"]["group_seed"] == (
            action["sampling"]["base_seed"] + 100 * battlefields + group)
        assert (game, action) == build(
            battlefields, group, action["sampling"]["base_seed"])

        if not reference:
            for stage, resources in enumerate(schedule):
                moves = reference_allocations(resources, battlefields)
                assert len(moves) == comb(resources + battlefields - 1, battlefields - 1)
                first_round = stage * ROUNDS_PER_RESOURCE + 1
                payoffs = {}
                for own, opp in product(moves, repeat=2):
                    scored = score_round(game, first_round, own, opp)
                    reward = scored["player_1_reward"]
                    assert reward in (-1, 0, 1)
                    assert scored["player_2_reward"] == -reward
                    assert reward == -score_round(game, first_round, opp, own)["player_1_reward"]
                    assert scored["battlefield_wins"]["player_1"] == sum(
                        x > y for x, y in zip(own, opp))
                    assert scored["battlefield_wins"]["player_2"] == sum(
                        x < y for x, y in zip(own, opp))
                    payoffs[own, opp] = reward

                lower, remainder = divmod(resources, battlefields)
                support = tuple(move for move in moves
                                if move.count(lower + 1) == remainder
                                and move.count(lower) == battlefields - remainder)
                levels = {}
                for level in LEVELS:
                    if level:
                        previous = support
                        values = {move: sum(payoffs[move, opp] for opp in previous)
                                  for move in moves}
                        best = max(values.values())
                        support = tuple(move for move in moves if values[move] == best)
                        expected = str(Fraction(best, len(previous)))
                    else:
                        expected = None
                    levels[level] = (support, expected)
                reference[resources] = levels

        for stage, resources in enumerate(schedule):
            for level in LEVELS:
                support, expected = reference[resources][level]
                actual = action["policies"][str(resources)][str(level)]
                assert actual["support"] == [list(move) for move in support]
                assert actual["probability_per_action"] == str(Fraction(1, len(support)))
                assert actual["best_expected_reward_against_previous_level"] == expected
            for offset in range(ROUNDS_PER_RESOURCE):
                number = stage * ROUNDS_PER_RESOURCE + offset + 1
                game_round = game["rounds"][number - 1]
                action_round = action["rounds"][number - 1]
                assert game_round == {"round": number,
                                      "resources_per_player": resources,
                                      "battlefield_count": battlefields}
                assert action_round["round"] == number
                for player in ("player_1", "player_2"):
                    for level in LEVELS:
                        choice = action_round[player]["actions"][str(level)]
                        support, _ = reference[resources][level]
                        assert tuple(choice) in support
                        assert choice == sampled_action(
                            action["sampling"]["group_seed"], number, player,
                            level, [list(move) for move in support])

        for p1_level, p2_level in product(LEVELS, repeat=2):
            result = score_levels(game, action, p1_level, p2_level)
            assert len(result["rounds"]) == 15
            assert result["total_reward"]["player_1"] == -result["total_reward"]["player_2"]
            assert all(record["player_1_reward"] == -record["player_2_reward"]
                       for record in result["rounds"])
        final_resources = schedule[-1]
        zero_tail = (0,) * (battlefields - 2)
        for illegal in ((final_resources - 1, 0, *zero_tail),
                        (0,) * (battlefields - 1),
                        (-1, final_resources + 1, *zero_tail),
                        (False, final_resources, *zero_tail)):
            try:
                score_round(game, 15, illegal, action["rounds"][-1]
                            ["player_2"]["actions"]["0"])
            except ValueError:
                pass
            else:
                raise AssertionError(f"Illegal allocation accepted: {illegal}")
        try:
            score_levels(game, action, True, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("Boolean level accepted")
        p1 = [record["player_1"]["actions"]["5"] for record in action["rounds"]]
        p2 = [record["player_2"]["actions"]["4"] for record in action["rounds"]]
        assert score_game(game, p1, p2)["total_reward"] == score_levels(
            game, action, 5, 4)["total_reward"]
        sampled_by_group.append(action)

    for player in ("player_1", "player_2"):
        for level in LEVELS:
            trajectories = {
                tuple(tuple(record[player]["actions"][str(level)])
                      for record in action["rounds"])
                for action in sampled_by_group
            }
            assert len(trajectories) == len(groups), (
                f"Repeated {battlefields}-battlefield trajectory for {player} Level {level}")


def validate(battlefields: list[int], groups: list[int]) -> None:
    for fields in battlefields:
        validate_variant(fields, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battlefields", type=int, nargs="+", choices=VARIANTS,
                        default=list(VARIANTS))
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    args = parser.parse_args()
    fields = sorted(set(args.battlefields))
    groups = sorted(set(args.groups))
    validate(fields, groups)
    print(f"Validated {len(fields)} variants × {len(groups)} groups × 15 rounds, "
          "all legal payoff pairs, Level 1–5 best responses, and 36 matchups each.")
