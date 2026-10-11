"""Check G3 deals, policies, exact best responses, sampled play and scoring."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import product

from generate import (CARDS, HAND_COUNT, LEVELS, NODES, POLICY_VERSION, QUESTIONS,
                      ROOT, build, question_id, sampled_action)
from score.score import DECISIONS, FOLDS, RANK, SHOWDOWNS, score_game, score_hand, score_levels


def exact_value(role: str, own_card: str, own_policy: dict,
                opponent_policy: dict) -> Fraction:
    """Independently enumerate every chance and action branch in the full hand."""
    other_role = "second" if role == "first" else "first"

    def branch(history: tuple[str, ...], other_card: str) -> Fraction:
        if history in SHOWDOWNS:
            winner = RANK[own_card] > RANK[other_card]
            stake = SHOWDOWNS[history]
            return Fraction(stake if winner else -stake)
        if history in FOLDS:
            winner_role = "first" if history == ("bet", "fold") else "second"
            return Fraction(1 if role == winner_role else -1)
        acting_role, node, legal = DECISIONS[history]
        distribution = (own_policy[node] if acting_role == role else
                        opponent_policy[other_role][other_card][node])
        return sum((distribution[action] * branch(history + (action,), other_card)
                    for action in legal), Fraction(0))

    return sum((Fraction(1, 2) * branch((), other_card)
                for other_card in CARDS if other_card != own_card), Fraction(0))


def fractions(policies: dict) -> dict:
    return {int(level): {role: {card: {
        node: {action: Fraction(str(prob)) for action, prob in distribution.items()}
        for node, distribution in nodes.items()}
        for card, nodes in cards.items()}
        for role, cards in roles.items()}
        for level, roles in policies.items()}


def validate_question(question_number: int) -> None:
    current_id = question_id(question_number)
    game = json.loads((ROOT / "game" / f"{current_id}.json").read_text(encoding="utf-8"))
    action = json.loads((ROOT / "action" / f"{current_id}.json").read_text(encoding="utf-8"))
    assert game["question_id"] == action["question_id"] == current_id
    assert game["task_id"] == action["task_id"] == "G3_kuhn_poker"
    assert game["sequential_actions"] is True
    assert game["deck"] == list(CARDS) and game["ante"] == game["bet"] == 1
    assert game["showdown_reveals_both_cards"] is True
    assert game["fold_reveals_cards"] is False
    assert action["levels"] == list(LEVELS)
    assert action["policy_version"] == POLICY_VERSION
    assert len(game["hands"]) == len(action["hands"]) == HAND_COUNT
    assert game["generation"]["question_seed"] == (
        game["generation"]["base_seed"] + question_number)
    assert action["sampling_seed"] == (
        game["generation"]["base_seed"] + question_number - 1)

    # The serialized dataset must be exactly reproducible from the declared seed.
    assert (game, action) == build(game["generation"]["base_seed"], question_number)
    policies = fractions(action["policies"])
    for level in LEVELS:
        for role, nodes in NODES.items():
            for card in CARDS:
                current = policies[level][role][card]
                assert set(current) == set(nodes)
                for node, legal in nodes.items():
                    distribution = current[node]
                    assert set(distribution) == set(legal)
                    assert sum(distribution.values()) == 1
                    assert all(0 <= probability <= 1 for probability in distribution.values())
                    if level == 0:
                        target = ("call" if "call" in legal else "bet") if card == "K" else (
                            "fold" if "fold" in legal else "check") if card == "J" else None
                        for move, probability in distribution.items():
                            assert probability == (Fraction(1, 2) if target is None
                                                   else int(move == target))

                if level >= 1:
                    opponent = policies[level - 1]
                    values = []
                    for choices in product(*nodes.values()):
                        pure = {node: {a: int(a == choice) for a in legal}
                                for (node, legal), choice in zip(nodes.items(), choices)}
                        values.append(exact_value(role, card, pure, opponent))
                    achieved = exact_value(role, card, current, opponent)
                    assert achieved == max(values), (level, role, card, achieved, max(values))

    for number, (hand, sampled) in enumerate(zip(game["hands"], action["hands"]), start=1):
        assert hand["hand"] == sampled["hand"] == number
        assert hand["seat_balance_round"] == (number + 1) // 2
        assert hand["first_player"] == ("player_1" if number % 2 else "player_2")
        assert set(hand["cards"].values()) | {hand["undealt_card"]} == set(CARDS)
        for player in ("player_1", "player_2"):
            role = "first" if player == hand["first_player"] else "second"
            assert sampled[player]["role"] == role
            card = hand["cards"][player]
            for level in LEVELS:
                for node, distribution in policies[level][role][card].items():
                    chosen = sampled[player]["actions"][str(level)][node]
                    assert chosen in NODES[role][node]
                    assert distribution[chosen] > 0
                    assert chosen == sampled_action(
                        action["sampling_seed"], number, player, level, node, distribution)

        for terminal in (*SHOWDOWNS, *FOLDS):
            result = score_hand(game, number, terminal)
            assert result["player_1_reward"] == -result["player_2_reward"]
            assert abs(result["player_1_reward"]) == (
                SHOWDOWNS[terminal] if terminal in SHOWDOWNS else 1)
            assert result["revealed_cards"] == (hand["cards"] if terminal in SHOWDOWNS else {})
            assert len(result["events"]) == len(terminal)
            for index, event in enumerate(result["events"]):
                assert event["public_history"] == list(terminal[:index])
                assert event["action"] == terminal[index]
                assert event["action"] in event["legal_actions"]
                assert event["private_card"] == hand["cards"][event["player"]]

    histories = []
    for p1_level, p2_level in product(LEVELS, repeat=2):
        result = score_levels(game, action, p1_level, p2_level)
        assert len(result["hands"]) == HAND_COUNT
        assert result["total_reward"]["player_1"] == -result["total_reward"]["player_2"]
        histories.append(result["hands"])
    assert score_game(game, [hand["history"] for hand in histories[0]])["total_reward"] == {
        p: sum(hand[f"{p}_reward"] for hand in histories[0])
        for p in ("player_1", "player_2")}
    for bad in ((), ("bet", "bet"), ("check", "call"),
                ("check", "check", "fold")):
        try:
            score_hand(game, 1, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Scorer accepted invalid history: {bad}")


def validate(questions=QUESTIONS) -> None:
    seen_deals = set()
    for number in questions:
        validate_question(number)
        current_id = question_id(number)
        game = json.loads((ROOT / "game" / f"{current_id}.json").read_text(encoding="utf-8"))
        deal_signature = tuple((hand["cards"]["player_1"], hand["cards"]["player_2"])
                               for hand in game["hands"])
        assert deal_signature not in seen_deals, f"Repeated deal schedule: {current_id}"
        seen_deals.add(deal_signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, nargs="+", choices=QUESTIONS,
                        default=list(QUESTIONS))
    selected = sorted(set(parser.parse_args().questions))
    validate(selected)
    print(f"Validated {len(selected)} G3 questions × {HAND_COUNT} hands, "
          "exact Level 1–5 best responses, and 36 matchups each.")
