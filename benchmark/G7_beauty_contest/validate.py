"""Validate the one-question G7 data, profile ordering, draws and scoring."""

from __future__ import annotations

import json
from fractions import Fraction

from generate import (LEVELS, MIXED_PROFILES, OPPONENT_LEVEL_PROFILES,
                      POLICY_VERSION, QUESTION_ID, ROOT, SCHEDULE,
                      level0_support, sampled_action)
from score.score import (PLAYERS, player_feedback, public_seat_map, score_game,
                         score_profile, score_round)


EXPECTED_LEVEL0_BOUNDS = (
    (0, 40), (0, 60), (0, 80), (0, 100), (20, 80),
    (27, 120), (20, 64), (24, 80), (0, 750), (0, 1000),
)


def validate() -> None:
    game = json.loads((ROOT / "game" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    action = json.loads((ROOT / "action" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    assert game["task_id"] == action["task_id"] == "G7_beauty_contest"
    assert game["question_id"] == action["question_id"] == QUESTION_ID
    assert game["player_count"] == 10 and game["opponent_count"] == 9
    assert game["simultaneous_actions"] is True
    assert action["policy_version"] == POLICY_VERSION
    assert action["levels"] == list(LEVELS)
    assert action["opponent_level_profiles"] == OPPONENT_LEVEL_PROFILES
    assert len(game["rounds"]) == len(action["rounds"]) == len(SCHEDULE) == 10
    assert len(list((ROOT / "game").glob("*.json"))) == 1
    assert len(list((ROOT / "action").glob("*.json"))) == 1

    seed = action["sampling"]["base_seed"]
    for number, ((low, high, p_text), bounds, game_row, action_row) in enumerate(
            zip(SCHEDULE, EXPECTED_LEVEL0_BOUNDS, game["rounds"], action["rounds"]),
            start=1):
        assert game_row == {"round": number, "range": [low, high], "p": p_text}
        assert action_row["round"] == number
        l0 = level0_support(low, high, Fraction(p_text))
        assert (l0[0], l0[-1]) == bounds
        policies = action_row["policies"]
        assert set(policies) == {str(level) for level in LEVELS}
        assert policies["0"]["support"] == l0
        assert Fraction(policies["0"]["probability_per_action"]) == Fraction(1, len(l0))
        assert Fraction(policies["0"]["mean"]) == Fraction(l0[0] + l0[-1], 2)
        assert policies["0"]["ideal_target"] is None
        previous_mean = Fraction(policies["0"]["mean"])
        for level in range(1, 6):
            current = policies[str(level)]
            ideal = Fraction(p_text) * previous_mean
            below = ideal.numerator // ideal.denominator
            nearest = below if ideal - below < Fraction(1, 2) else below + 1
            expected = min(high, max(low, nearest))
            assert current["ideal_target"] == str(ideal)
            assert current["support"] == [expected]
            assert current["mean"] == str(expected)
            previous_mean = Fraction(expected)

        rows = action_row["player_1"]["actions"]
        assert list(rows) == list(OPPONENT_LEVEL_PROFILES)
        assert all(len(choices) == 9 and all(type(x) is int and low <= x <= high
                                               for x in choices)
                   for choices in rows.values())
        for level in LEVELS:
            support = policies[str(level)]["support"]
            assert support and support == sorted(set(support))
            assert all(low <= x <= high for x in support)
            assert Fraction(policies[str(level)]["probability_per_action"]) == Fraction(1, len(support))
            assert rows[str(level)] == [sampled_action(seed, number, seat, level, support)
                                        for seat in range(2, 11)]
        for label, profile in MIXED_PROFILES.items():
            assert rows[label] == [rows[str(level)][seat - 2]
                                   for seat, level in enumerate(profile, start=2)]

    # Known ten-player ties, an outside-the-action-range target, and arbitrary actions.
    tied = score_round(game, 1, 20, [20] * 9)
    assert tied["target"] == "40/3" and tied["winners"] == list(PLAYERS)
    assert all(value == "1/10" for value in tied["reward_fractions"].values())
    outside = score_round(game, 4, 100, [100] * 9)
    assert outside["target"] == "125" and outside["winners"] == list(PLAYERS)
    unique = score_round(game, 3, 0, list(range(10, 100, 10)))
    assert unique["target"] == "36" and unique["winners"] == ["player_5"]
    for bad in ([0] * 8, [0] * 10, [0] * 8 + [101]):
        try:
            score_round(game, 3, 0, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid opponent actions were accepted")

    focal = [row["range"][0] for row in game["rounds"]]
    for label in OPPONENT_LEVEL_PROFILES:
        result = score_profile(game, action, label, focal)
        assert len(result["rounds"]) == 10
        assert result["profile"] == label
        assert sum(Fraction(value) for value in result["total_reward_exact"].values()) == 10
        raw = score_game(game, focal, [row["player_1"]["actions"][label]
                                       for row in action["rounds"]])
        assert raw["total_reward_exact"] == result["total_reward_exact"]
        seat_map = public_seat_map(action, label)
        assert seat_map == public_seat_map(action, label)
        assert set(seat_map) == set(seat_map.values()) == set(PLAYERS)
        feedback = player_feedback(result["rounds"][0], seat_map)
        assert feedback["actions"]["player_1"] == focal[0]
        assert sum(feedback["rewards"].values()) == 1.0
        assert list(feedback["actions"]) == list(PLAYERS)
        assert all(feedback["actions"][public] == result["rounds"][0]["actions"][internal]
                   for internal, public in seat_map.items())


if __name__ == "__main__":
    validate()
    print("Validated G7-Q01: ten rounds, six pure and five mixed profiles.")
