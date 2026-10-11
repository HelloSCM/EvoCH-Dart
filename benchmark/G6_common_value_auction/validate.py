"""Validate G6 sampling, exact best responses, privacy, and scoring."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import product

from generate import (BID_RANGE, ERROR_RANGE, GROUPS, LEVELS, PLAYERS,
                      POLICY_VERSION, ROOT, ROUNDS_PER_QUESTION, SIGNAL_RANGE,
                      TASK_ID, VALUE_RANGE, build, possible_values, question_id,
                      sample_error, sample_value)
from score.score import (player_feedback, player_observation, score_game,
                         score_levels, score_round)


def check_policies(policies: dict) -> None:
    assert set(policies) == {str(s) for s in range(SIGNAL_RANGE[0], SIGNAL_RANGE[1] + 1)}
    for signal in range(SIGNAL_RANGE[0], SIGNAL_RANGE[1] + 1):
        by_level = policies[str(signal)]
        assert set(by_level) == {str(level) for level in LEVELS}
        assert by_level["0"] == {
            "support": [signal], "probability_per_action": "1",
            "best_expected_reward_against_previous_level": None,
        }
        values = list(possible_values(signal))
        assert values
        for level in range(1, max(LEVELS) + 1):
            # Independent direct enumeration of every (V, opponent error, bid).
            expected_numerators = []
            for bid in range(BID_RANGE[0], BID_RANGE[1] + 1):
                numerator = 0
                for value in values:
                    for opponent_error in range(ERROR_RANGE[0], ERROR_RANGE[1] + 1):
                        opponent_signal = value + opponent_error
                        opponent_bid = policies[str(opponent_signal)][str(level - 1)][
                            "support"][0]
                        share_times_two = 2 if bid > opponent_bid else (
                            1 if bid == opponent_bid else 0)
                        numerator += (value - bid) * share_times_two
                expected_numerators.append(numerator)
            maximum = max(expected_numerators)
            best_bid = expected_numerators.index(maximum)  # first = lower bid
            denominator = 2 * len(values) * (ERROR_RANGE[1] - ERROR_RANGE[0] + 1)
            assert by_level[str(level)] == {
                "support": [best_bid],
                "probability_per_action": "1",
                "best_expected_reward_against_previous_level": str(Fraction(
                    maximum, denominator)),
            }, (signal, level, by_level[str(level)])


def check_settlement() -> None:
    probe = {"question_id": "G6-PROBE", "setting": {"bid_range": list(BID_RANGE)},
             "rounds": [{"round": 1, "true_value": 20}]}
    cases = ((0, 0, 20), (70, 70, 20), (70, 69, 20),
             (0, 100, 90), (100, 0, 90), (100, 100, 90))
    for bid_1, bid_2, value in cases:
        probe["rounds"][0]["true_value"] = value
        scored = score_round(probe, 1, bid_1, bid_2)
        assert scored["true_value"] == value
        assert scored["tie"] == (bid_1 == bid_2)
        for player, own_bid, other_bid in (("player_1", bid_1, bid_2),
                                           ("player_2", bid_2, bid_1)):
            share = 1 if own_bid > other_bid else (
                Fraction(1, 2) if own_bid == other_bid else 0)
            assert scored["item_shares"][player] == share
            assert scored["payments"][player] == own_bid * share
            assert scored[f"{player}_reward"] == (value - own_bid) * share
    assert score_round(probe, 1, 100, 0)["player_1_reward"] == -10
    for invalid in (-1, 101, True, 1.0, "10"):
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


def validate(groups: list[int]) -> None:
    check_settlement()
    reference_policies = None
    for group in groups:
        current_id = question_id(group)
        game = json.loads((ROOT / "game" / f"{current_id}.json").read_text(
            encoding="utf-8"))
        action = json.loads((ROOT / "action" / f"{current_id}.json").read_text(
            encoding="utf-8"))
        assert game["task_id"] == action["task_id"] == TASK_ID
        assert game["question_id"] == action["question_id"] == current_id
        assert game["setting"] == {
            "value_range": list(VALUE_RANGE), "error_range": list(ERROR_RANGE),
            "signal_range": list(SIGNAL_RANGE), "bid_range": list(BID_RANGE),
        }
        assert game["player_count"] == 2 and game["simultaneous_actions"] is True
        assert action["policy_version"] == POLICY_VERSION
        assert action["levels"] == list(LEVELS)
        assert len(game["rounds"]) == len(action["rounds"]) == ROUNDS_PER_QUESTION
        assert game["generation"] == action["sampling"]
        assert game["generation"]["group_seed"] == (
            game["generation"]["base_seed"] + 6000 + group)
        assert (game, action) == build(group, game["generation"]["base_seed"])
        if reference_policies is None:
            check_policies(action["policies"])
            reference_policies = action["policies"]
        else:
            assert action["policies"] == reference_policies

        group_seed = game["generation"]["group_seed"]
        for number, (game_round, action_round) in enumerate(
                zip(game["rounds"], action["rounds"]), start=1):
            assert game_round["round"] == action_round["round"] == number
            value = game_round["true_value"]
            assert VALUE_RANGE[0] <= value <= VALUE_RANGE[1]
            assert value == sample_value(group_seed, number)
            for player in PLAYERS:
                error = game_round["errors"][player]
                signal = game_round["private_signals"][player]
                assert ERROR_RANGE[0] <= error <= ERROR_RANGE[1]
                assert error == sample_error(group_seed, number, player)
                assert signal == value + error
                assert SIGNAL_RANGE[0] <= signal <= SIGNAL_RANGE[1]
                sampled = action_round[player]["actions"]
                assert set(sampled) == {str(level) for level in LEVELS}
                for level in LEVELS:
                    bid = sampled[str(level)]
                    assert type(bid) is int and BID_RANGE[0] <= bid <= BID_RANGE[1]
                    assert bid == action["policies"][str(signal)][str(level)][
                        "support"][0]
                observation = player_observation(game, number, player)
                assert observation["private_signal"] == signal
                assert "true_value" not in observation
                assert "private_signals" not in observation
                assert "errors" not in observation
                assert "rounds" not in observation
            scored = score_round(game, number,
                                 action_round["player_1"]["actions"]["0"],
                                 action_round["player_2"]["actions"]["0"])
            for player in PLAYERS:
                opponent = PLAYERS[1] if player == PLAYERS[0] else PLAYERS[0]
                feedback = player_feedback(scored, player)
                assert feedback == {
                    "round": number, "player": player, "true_value": value,
                    "opponent_bid": scored["bids"][opponent],
                    "own_reward": scored[f"{player}_reward"],
                }
                assert "private_signals" not in feedback
                assert "errors" not in feedback

        for level_1, level_2 in product(LEVELS, repeat=2):
            scored = score_levels(game, action, level_1, level_2)
            bids_1 = [record["player_1"]["actions"][str(level_1)]
                      for record in action["rounds"]]
            bids_2 = [record["player_2"]["actions"][str(level_2)]
                      for record in action["rounds"]]
            assert scored == {**score_game(game, bids_1, bids_2),
                              "player_1_level": level_1,
                              "player_2_level": level_2}
        for invalid_level in (True, -1, 6):
            try:
                score_levels(game, action, invalid_level, 0)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Illegal level accepted: {invalid_level!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, nargs="+", choices=GROUPS,
                        default=list(GROUPS))
    args = parser.parse_args()
    groups = sorted(set(args.groups))
    validate(groups)
    print(f"Validated {len(groups)} groups × {ROUNDS_PER_QUESTION} rounds, "
          "all exact Level 1–5 policies, privacy, and 36 matchups per group.")
