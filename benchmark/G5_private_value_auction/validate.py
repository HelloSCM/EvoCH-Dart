"""Validate G5 files, exact level-k best responses, and auction settlement."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import product

from generate import (GROUPS, LEVELS, PLAYERS, POLICY_VERSION, ROOT,
                      ROUNDS_PER_QUESTION, TASK_ID, VALUE_LIMITS, build,
                      question_id, sample_level_0, sample_value)
from score.score import (player_feedback, player_observation, score_game,
                         score_levels, score_round)


# Level 1–4 bids shown in the G5 task document for K=10.
K10_DOCUMENT_TABLE = (
    (0, 0, 0, 0), (1, 1, 1, 1), (1, 2, 1, 1), (1, 2, 3, 1),
    (2, 3, 3, 2), (2, 3, 3, 4), (2, 3, 4, 4), (3, 3, 4, 4),
    (3, 3, 4, 4), (3, 4, 4, 5),
)


def check_policies(policies: dict, value_limit: int) -> None:
    assert set(policies) == {str(value) for value in range(1, value_limit + 1)}
    for value in range(1, value_limit + 1):
        level_0 = policies[str(value)]["0"]
        assert level_0 == {
            "support": list(range(value)),
            "probability_per_action": str(Fraction(1, value)),
            "best_expected_reward_against_previous_level": None,
        }

    for level in range(1, max(LEVELS) + 1):
        for own_value in range(1, value_limit + 1):
            expected_rewards = {}
            for own_bid in range(own_value):
                reward = Fraction(0)
                for opponent_value in range(1, value_limit + 1):
                    opponent_policy = policies[str(opponent_value)][str(level - 1)]
                    opponent_probability = Fraction(
                        opponent_policy["probability_per_action"]) / value_limit
                    for opponent_bid in opponent_policy["support"]:
                        item_share = (1 if own_bid > opponent_bid else
                                      Fraction(1, 2) if own_bid == opponent_bid else 0)
                        reward += (own_value - own_bid) * item_share * opponent_probability
                expected_rewards[own_bid] = reward
            highest_reward = max(expected_rewards.values())
            best_bid = min(bid for bid, reward in expected_rewards.items()
                           if reward == highest_reward)
            policy = policies[str(own_value)][str(level)]
            assert policy == {
                "support": [best_bid],
                "probability_per_action": "1",
                "best_expected_reward_against_previous_level": str(highest_reward),
            }, (value_limit, level, own_value, policy)
            if value_limit == 10 and level <= 4:
                assert best_bid == K10_DOCUMENT_TABLE[own_value - 1][level - 1]

    # The complete deterministic policies for Level 1–5 differ at both K settings.
    for left, right in product(range(1, 6), repeat=2):
        if left < right:
            assert any(policies[str(value)][str(left)]["support"] !=
                       policies[str(value)][str(right)]["support"]
                       for value in range(1, value_limit + 1))


def check_settlement(value_limit: int) -> None:
    probe = {"question_id": "G5-PROBE", "rounds": [
        {"round": 1, "private_values": {"player_1": 1, "player_2": 1}}
    ]}
    for v1, v2 in product(range(1, value_limit + 1), repeat=2):
        probe["rounds"][0]["private_values"] = {"player_1": v1, "player_2": v2}
        for b1, b2 in product(range(v1), range(v2)):
            scored = score_round(probe, 1, b1, b2)
            p1_share = 1 if b1 > b2 else 0 if b1 < b2 else Fraction(1, 2)
            p2_share = 1 - p1_share if b1 != b2 else Fraction(1, 2)
            assert scored["item_shares"] == {
                "player_1": p1_share, "player_2": p2_share}
            assert scored["payments"] == {
                "player_1": b1 * p1_share, "player_2": b2 * p2_share}
            assert scored["player_1_reward"] == (v1 - b1) * p1_share
            assert scored["player_2_reward"] == (v2 - b2) * p2_share
            assert scored["tie"] == (b1 == b2)
            assert scored["winners"] == (["player_1", "player_2"] if b1 == b2 else
                                          ["player_1"] if b1 > b2 else ["player_2"])

    for invalid in (-1, value_limit, True, 1.0):
        try:
            score_round(probe, 1, invalid, 0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Illegal bid accepted: {invalid!r}")
    for invalid_round in (0, 2, True):
        try:
            score_round(probe, invalid_round, 0, 0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Illegal round accepted: {invalid_round!r}")


def validate(limits: list[int], groups: list[int]) -> None:
    for value_limit in limits:
        reference_policies = None
        check_settlement(value_limit)
        for group in groups:
            current_id = question_id(value_limit, group)
            game = json.loads((ROOT / "game" / f"{current_id}.json").read_text(
                encoding="utf-8"))
            action = json.loads((ROOT / "action" / f"{current_id}.json").read_text(
                encoding="utf-8"))
            assert game["task_id"] == action["task_id"] == TASK_ID
            assert game["question_id"] == action["question_id"] == current_id
            assert game["setting"] == {"value_limit": value_limit,
                                       "value_range": [1, value_limit]}
            assert game["player_count"] == 2 and game["simultaneous_actions"] is True
            assert action["policy_version"] == POLICY_VERSION
            assert action["levels"] == list(LEVELS)
            assert len(game["rounds"]) == len(action["rounds"]) == ROUNDS_PER_QUESTION
            assert game["generation"] == action["sampling"]
            assert (game, action) == build(value_limit, group,
                                           game["generation"]["base_seed"])
            if reference_policies is None:
                check_policies(action["policies"], value_limit)
                reference_policies = action["policies"]
            else:
                assert action["policies"] == reference_policies

            group_seed = game["generation"]["group_seed"]
            for number, (game_round, action_round) in enumerate(
                    zip(game["rounds"], action["rounds"]), start=1):
                assert game_round["round"] == action_round["round"] == number
                for player in PLAYERS:
                    value = game_round["private_values"][player]
                    assert 1 <= value <= value_limit
                    assert game_round["legal_bid_ranges"][player] == [0, value - 1]
                    assert value == sample_value(group_seed, number, player, value_limit)
                    sampled = action_round[player]["actions"]
                    assert set(sampled) == {str(level) for level in LEVELS}
                    assert sampled["0"] == sample_level_0(group_seed, number,
                                                            player, value)
                    for level in LEVELS:
                        bid = sampled[str(level)]
                        assert type(bid) is int and 0 <= bid < value
                        assert bid in action["policies"][str(value)][str(level)]["support"]
                    observation = player_observation(game, number, player)
                    assert observation["private_value"] == value
                    assert "private_values" not in observation
                    assert "rounds" not in observation
                scored_round = score_round(
                    game, number,
                    action_round["player_1"]["actions"]["0"],
                    action_round["player_2"]["actions"]["0"])
                for player in PLAYERS:
                    feedback = player_feedback(scored_round, player)
                    assert feedback["own_reward"] == scored_round[f"{player}_reward"]
                    assert "private_values" not in feedback
                    assert "payments" not in feedback
                    assert "player_1_reward" not in feedback
                    assert "player_2_reward" not in feedback

            for level_1, level_2 in product(LEVELS, repeat=2):
                scored = score_levels(game, action, level_1, level_2)
                p1 = [record["player_1"]["actions"][str(level_1)]
                      for record in action["rounds"]]
                p2 = [record["player_2"]["actions"][str(level_2)]
                      for record in action["rounds"]]
                assert scored == {**score_game(game, p1, p2),
                                  "player_1_level": level_1,
                                  "player_2_level": level_2}
            try:
                score_levels(game, action, True, 0)
            except ValueError:
                pass
            else:
                raise AssertionError("Boolean level accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", choices=VALUE_LIMITS,
                        default=list(VALUE_LIMITS))
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    args = parser.parse_args()
    limits, groups = sorted(set(args.k)), sorted(set(args.groups))
    validate(limits, groups)
    print(f"Validated {len(limits)} K variants × {len(groups)} groups × "
          f"{ROUNDS_PER_QUESTION} rounds, exact policies, all legal settlements, "
          "and 36 level matchups per setting.")
