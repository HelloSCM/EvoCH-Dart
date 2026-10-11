"""Check the fixed G2 schedule, Level 0–5 labels and all legal payoffs."""

from __future__ import annotations

import json

from generate import LEVELS, POLICY_VERSION, QUESTION_ID, ROOT, SCHEDULE
from score.score import score_game, score_round


EXPECTED_ACTIONS = (
    (25, 22, 19, 16, 13, 10),
    (24, 22, 20, 18, 16, 14),
    (25, 24, 23, 22, 21, 20),
    (25, 23, 21, 19, 17, 15),
    (24, 23, 22, 21, 20, 19),
    (24, 23, 22, 21, 24, 23),
    (25, 23, 21, 19, 25, 23),
    (24, 22, 20, 18, 16, 24),
    (25, 21, 17, 25, 21, 17),
    (24, 19, 24, 19, 24, 19),
)


def validate() -> None:
    game = json.loads((ROOT / "game" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    action = json.loads((ROOT / "action" / f"{QUESTION_ID}.json").read_text(encoding="utf-8"))
    assert game["question_id"] == action["question_id"] == QUESTION_ID
    assert game["task_id"] == action["task_id"] == "G2_gap_bonus_number_choice"
    assert game["player_count"] == 2 and game["simultaneous_actions"] is True
    assert game["bonus_rule"] == "U-L+10"
    assert action["policy_version"] == POLICY_VERSION
    assert action["levels"] == list(LEVELS)
    assert len(game["rounds"]) == len(action["rounds"]) == len(SCHEDULE) == 10

    for number, ((low, high, gap), expected_actions, game_round, action_round) in enumerate(
            zip(SCHEDULE, EXPECTED_ACTIONS, game["rounds"], action["rounds"]), start=1):
        assert game_round == {"round": number, "range": [low, high],
                              "d": gap, "bonus": high - low + 10}
        assert action_round["round"] == number
        assert action_round["cycle_period"] == (high - low) // gap + 1
        for player in ("player_1", "player_2"):
            actual = action_round[player]["actions"]
            assert actual == {str(level): value for level, value in enumerate(expected_actions)}

        for p1 in range(low, high + 1):
            for p2 in range(low, high + 1):
                actual = score_round(game, number, p1, p2)
                earned_1, earned_2 = p1 == p2 - gap, p2 == p1 - gap
                assert not (earned_1 and earned_2)
                for player, choice, earned in (("player_1", p1, earned_1),
                                               ("player_2", p2, earned_2)):
                    result = actual[player]
                    assert result == {
                        "action": choice, "base_reward": choice,
                        "bonus_earned": earned,
                        "bonus_reward": high - low + 10 if earned else 0,
                        "total_reward": choice + (high - low + 10 if earned else 0),
                    }

    signatures = {level: tuple(row[level] for row in EXPECTED_ACTIONS) for level in LEVELS}
    assert len(set(signatures.values())) == len(LEVELS)
    p1_sequence = [row[5] for row in EXPECTED_ACTIONS]
    p2_sequence = [row[4] for row in EXPECTED_ACTIONS]
    whole_game = score_game(game, p1_sequence, p2_sequence)
    assert len(whole_game["rounds"]) == 10
    for player in ("player_1", "player_2"):
        total = sum(row[player]["total_reward"] for row in whole_game["rounds"])
        assert whole_game["total_reward"][player] == total
        assert whole_game["average_reward"][player] == total / 10


if __name__ == "__main__":
    validate()
    print("Validated G2-Q01: 10 rounds, six levels and all legal action pairs.")
