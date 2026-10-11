"""Validate G8 data, exact level responses, profile ordering and all payoffs."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import product

from generate import (LEVELS, MIXED_PROFILES, OPPONENT_LEVEL_PROFILES,
                      POLICY_VERSION, QUESTION_ID, ROOT, SCHEDULE,
                      level_zero_action)
from score.score import (PLAYERS, player_feedback, player_observation,
                         public_seat_map, score_game, score_profile, score_round)


def independent_values(upper: int, threshold: int,
                       previous_support: list[int]) -> dict[str, Fraction]:
    outcomes = list(product(previous_support, repeat=3))
    return {
        str(contribution): Fraction(
            6 * sum(sum(opponents) + contribution >= threshold
                    for opponents in outcomes), len(outcomes)) - contribution
        for contribution in range(upper + 1)
    }


def validate() -> None:
    game = json.loads((ROOT / "game" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    action = json.loads((ROOT / "action" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    assert game["task_id"] == action["task_id"] == "G8_threshold_public_goods"
    assert game["question_id"] == action["question_id"] == QUESTION_ID
    assert game["player_count"] == 4 and game["opponent_count"] == 3
    assert game["focal_player"] == "player_1" and game["simultaneous_actions"] is True
    assert game["public_reward"] == 6 and game["unit_contribution_cost"] == 1
    assert action["policy_version"] == POLICY_VERSION
    assert action["levels"] == list(LEVELS)
    assert action["best_response_model"] == (
        "level_k_previous_level_three_deterministic_opponents")
    assert action["opponent_level_profiles"] == OPPONENT_LEVEL_PROFILES
    assert len(game["rounds"]) == len(action["rounds"]) == len(SCHEDULE) == 10
    assert len(list((ROOT / "game").glob("*.json"))) == 1
    assert len(list((ROOT / "action").glob("*.json"))) == 1

    assert type(action["public_seat_permutation"]["base_seed"]) is int
    assert action["public_seat_permutation"]["algorithm"] == "sha256_seeded_python_random"
    assert [level_zero_action(upper, threshold) for upper, threshold in
            ((2, 2), (2, 3), (2, 6), (3, 10))] == [0, 1, 1, 2]
    expected_level_zero = (1, 1, 1, 1, 2, 1, 2, 2, 2, 2)
    for number, ((upper, threshold), game_row, action_row) in enumerate(
            zip(SCHEDULE, game["rounds"], action["rounds"]), start=1):
        assert game_row == {"round": number, "contribution_range": [0, upper],
                            "threshold": threshold}
        assert action_row["round"] == number
        policies = action_row["policies"]
        assert set(policies) == {str(level) for level in LEVELS}
        assert policies["0"] == {
            "support": [expected_level_zero[number - 1]],
            "probability_per_action": "1",
            "expected_reward_by_action": None,
            "best_expected_reward_against_previous_level": None,
        }
        for level in range(1, 6):
            previous = policies[str(level - 1)]["support"]
            values = independent_values(upper, threshold, previous)
            best = max(values.values())
            expected_support = [contribution for contribution in range(upper + 1)
                                if values[str(contribution)] == best]
            policy = policies[str(level)]
            assert policy["support"] == expected_support
            assert policy["probability_per_action"] == str(Fraction(1, len(expected_support)))
            assert policy["expected_reward_by_action"] == {
                choice: str(value) for choice, value in values.items()}
            assert policy["best_expected_reward_against_previous_level"] == str(best)

        rows = action_row["player_1"]["actions"]
        assert list(rows) == list(OPPONENT_LEVEL_PROFILES)
        assert all(len(choices) == 3 and all(type(x) is int and 0 <= x <= upper
                                               for x in choices)
                   for choices in rows.values())
        for level in LEVELS:
            support = policies[str(level)]["support"]
            assert len(support) == 1
            assert rows[str(level)] == support * 3
        for label, profile in MIXED_PROFILES.items():
            assert rows[label] == [rows[str(level)][seat - 2]
                                   for seat, level in enumerate(profile, start=2)]

        observation = player_observation(game, number)
        assert observation["contribution_range"] == [0, upper]
        assert observation["threshold"] == threshold
        assert "opponent_level_profiles" not in observation
        assert "rounds" not in observation

        # Exhaust every legal four-player action, including successes at T.
        for choices in product(range(upper + 1), repeat=4):
            result = score_round(game, number, choices[0], choices[1:])
            success = sum(choices) >= threshold
            assert result["total_contribution"] == sum(choices)
            assert result["success"] is success
            assert result["public_reward_received"] == (6 if success else 0)
            assert result["rewards"] == {
                player: (6 if success else 0) - choice
                for player, choice in zip(PLAYERS, choices)}

    first = action["rounds"][0]["policies"]
    assert first["1"]["expected_reward_by_action"] == {
        "0": "6", "1": "5", "2": "4"}
    assert [first[str(level)]["support"] for level in LEVELS] == [
        [1], [0], [0], [0], [0], [0]]

    success = score_round(game, 1, 0, [1, 1, 1])
    assert success["success"] is True and success["rewards"] == {
        "player_1": 6, "player_2": 5, "player_3": 5, "player_4": 5}
    failure = score_round(game, 1, 0, [0, 1, 1])
    assert failure["success"] is False and failure["rewards"] == {
        "player_1": 0, "player_2": 0, "player_3": -1, "player_4": -1}
    for focal, others in ((True, [0, 0, 0]), (0, [0, 0]),
                          (0, [0, 0, 3]), (0, [0, False, 0])):
        try:
            score_round(game, 1, focal, others)
        except ValueError:
            pass
        else:
            raise AssertionError("Illegal contribution was accepted")

    focal = [0] * 10
    for label, profile in OPPONENT_LEVEL_PROFILES.items():
        result = score_profile(game, action, label, focal)
        assert len(result["rounds"]) == 10 and result["profile"] == label
        raw = score_game(game, focal, [row["player_1"]["actions"][label]
                                       for row in action["rounds"]])
        assert raw["total_reward"] == result["total_reward"]
        for player in PLAYERS:
            assert result["total_reward"][player] == sum(
                row["rewards"][player] for row in result["rounds"])
        seat_map = public_seat_map(action, label)
        assert seat_map == public_seat_map(action, label)
        assert set(seat_map) == set(seat_map.values()) == set(PLAYERS)
        if len(set(profile)) > 1:
            inverse = {public: internal for internal, public in seat_map.items()}
            public_levels = [profile[PLAYERS.index(inverse[public]) - 1]
                             for public in PLAYERS[1:]]
            assert public_levels != profile
        feedback = player_feedback(result["rounds"][0], seat_map)
        assert list(feedback["actions"]) == list(PLAYERS)
        assert all(feedback["actions"][public] == result["rounds"][0]["actions"][internal]
                   for internal, public in seat_map.items())
        assert feedback["success"] == result["rounds"][0]["success"]


if __name__ == "__main__":
    validate()
    print("Validated G8-Q01: ten rounds, exact Level 0–5 policies and eleven profiles.")
