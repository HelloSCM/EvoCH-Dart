"""Generate twenty 20-hand Kuhn poker settings and Level 0–5 policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_ID = "G3_kuhn_poker"
POLICY_VERSION = "g3_level_k_v2"
CARDS = ("J", "Q", "K")
RANK = {card: rank for rank, card in enumerate(CARDS)}
LEVELS = range(6)
HAND_COUNT = 20
QUESTIONS = range(1, 21)
NODES = {"first": {"start": ("check", "bet"),
                   "check_bet": ("fold", "call")},
         "second": {"bet": ("fold", "call"),
                    "check": ("check", "bet")}}
HALF = Fraction(1, 2)


def probability_map(actions: tuple[str, str], chosen: tuple[str, ...]) -> dict[str, Fraction]:
    weight = Fraction(1, len(chosen))
    return {action: weight if action in chosen else Fraction(0) for action in actions}


def best_response(values: dict[str, Fraction]) -> dict[str, Fraction]:
    best = max(values.values())
    return probability_map(tuple(values), tuple(a for a, v in values.items() if v == best))


def showdown(own_card: str, opponent_card: str, stake: int) -> Fraction:
    return Fraction(stake if RANK[own_card] > RANK[opponent_card] else -stake)


def posterior(own_card: str, likelihood: dict[str, Fraction]) -> tuple[Fraction, dict[str, Fraction] | None]:
    """Return event probability and card posterior; own card is never a candidate."""
    others = [card for card in CARDS if card != own_card]
    weights = {card: HALF * likelihood[card] for card in others}
    reach = sum(weights.values(), Fraction(0))
    return reach, ({card: weight / reach for card, weight in weights.items()}
                   if reach else None)


def weighted_value(values: dict[str, Fraction], belief: dict[str, Fraction]) -> Fraction:
    return sum((belief[card] * value for card, value in values.items()), Fraction(0))


def solve_policy(own_role: str, own_card: str,
                 opponent_policy: dict[str, dict[str, dict[str, Fraction]]]
                 ) -> tuple[dict[str, dict[str, Fraction]], dict[str, dict]]:
    """Exact best response at each information set, including continuation play."""
    opponent_role = "second" if own_role == "first" else "first"
    other_cards = [card for card in CARDS if card != own_card]
    opp = opponent_policy[opponent_role]
    policy: dict[str, dict[str, Fraction]] = {}
    evidence: dict[str, dict] = {}

    def finish(node: str, reach: Fraction, belief: dict[str, Fraction] | None,
               values: dict[str, Fraction] | None) -> None:
        legal = NODES[own_role][node]
        policy[node] = (best_response(values) if values is not None else
                        probability_map(legal, legal))
        evidence[node] = {
            "reach_probability": str(reach),
            "opponent_card_posterior": ({card: str(prob) for card, prob in belief.items()}
                                        if belief is not None else None),
            "action_values": ({action: str(value) for action, value in values.items()}
                              if values is not None else None),
        }

    if own_role == "second":
        for node in ("bet", "check"):
            reach, belief = posterior(
                own_card, {card: opp[card]["start"][node] for card in other_cards})
            values = None
            if belief is not None:
                if node == "bet":
                    values = {
                        "fold": Fraction(-1),
                        "call": weighted_value(
                            {card: showdown(own_card, card, 2) for card in other_cards}, belief),
                    }
                else:
                    bet_values = {
                        card: opp[card]["check_bet"]["fold"] * 1 +
                              opp[card]["check_bet"]["call"] * showdown(own_card, card, 2)
                        for card in other_cards
                    }
                    values = {
                        "check": weighted_value(
                            {card: showdown(own_card, card, 1) for card in other_cards}, belief),
                        "bet": weighted_value(bet_values, belief),
                    }
            finish(node, reach, belief, values)
    else:
        reach, belief = posterior(
            own_card, {card: opp[card]["check"]["bet"] for card in other_cards})
        continuation_values = None
        if belief is not None:
            continuation_values = {
                "fold": Fraction(-1),
                "call": weighted_value(
                    {card: showdown(own_card, card, 2) for card in other_cards}, belief),
            }
        finish("check_bet", reach, belief, continuation_values)

        start_bet = sum((HALF * (
            opp[card]["bet"]["fold"] * 1 +
            opp[card]["bet"]["call"] * showdown(own_card, card, 2))
            for card in other_cards), Fraction(0))
        start_check = sum((HALF * (
            opp[card]["check"]["check"] * showdown(own_card, card, 1) +
            opp[card]["check"]["bet"] * (
                policy["check_bet"]["fold"] * -1 +
                policy["check_bet"]["call"] * showdown(own_card, card, 2)))
            for card in other_cards), Fraction(0))
        finish("start", Fraction(1), {card: HALF for card in other_cards},
               {"check": start_check, "bet": start_bet})

    return policy, evidence


def derive_policies() -> tuple[dict, dict]:
    policies: dict[int, dict] = {}
    evidence: dict[int, dict] = {}
    for level in LEVELS:
        policies[level], evidence[level] = {}, {}
        for role, nodes in NODES.items():
            policies[level][role], evidence[level][role] = {}, {}
            for card in CARDS:
                if level == 0:
                    policy = {}
                    for node, legal in nodes.items():
                        if card == "K":
                            chosen = ("call",) if "call" in legal else ("bet",)
                        elif card == "J":
                            chosen = ("fold",) if "fold" in legal else ("check",)
                        else:
                            chosen = legal
                        policy[node] = probability_map(legal, chosen)
                    reasons = {"rule": "fixed_card_strength_strategy"}
                else:
                    policy, reasons = solve_policy(role, card, policies[level - 1])
                policies[level][role][card] = policy
                evidence[level][role][card] = reasons
    return policies, evidence


def sampled_action(seed: int, hand: int, player: str, level: int,
                   node: str, distribution: dict[str, Fraction]) -> str:
    key = f"{seed}:{hand}:{player}:{level}:{node}".encode("ascii")
    draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    rng = random.Random(draw_seed)
    draw = rng.random()
    cumulative = 0.0
    for action, probability in distribution.items():
        cumulative += float(probability)
        if draw < cumulative:
            return action
    return next(reversed(distribution))


def serialize_policy(policy: dict) -> dict:
    return {str(level): {
        role: {card: {
            node: {action: float(probability) for action, probability in actions.items()}
            for node, actions in policy[level][role][card].items()}
            for card in CARDS}
        for role in NODES}
        for level in LEVELS}


def question_id(number: int) -> str:
    if number not in QUESTIONS:
        raise ValueError(f"Question number must be between 1 and {len(QUESTIONS)}")
    return f"G3-Q{number:02d}"


def build(seed: int = 20261023, number: int = 1) -> tuple[dict, dict]:
    current_id = question_id(number)
    question_seed = seed + number
    sampling_seed = seed + number - 1
    policies, evidence = derive_policies()
    rng = random.Random(question_seed)
    game_hands, action_hands = [], []
    for hand in range(1, HAND_COUNT + 1):
        first = "player_1" if hand % 2 else "player_2"
        second = "player_2" if first == "player_1" else "player_1"
        p1_card, p2_card = rng.sample(CARDS, 2)
        dealt = {"player_1": p1_card, "player_2": p2_card}
        game_hands.append({
            "hand": hand, "seat_balance_round": (hand + 1) // 2,
            "first_player": first, "second_player": second,
            "cards": dealt,
            "undealt_card": next(card for card in CARDS if card not in dealt.values()),
        })
        sampled = {"hand": hand}
        for player in ("player_1", "player_2"):
            role = "first" if player == first else "second"
            card = dealt[player]
            sampled[player] = {
                "role": role,
                "actions": {str(level): {
                    node: sampled_action(sampling_seed, hand, player, level, node, distribution)
                    for node, distribution in policies[level][role][card].items()}
                    for level in LEVELS},
            }
        action_hands.append(sampled)

    game = {
        "task_id": TASK_ID, "question_id": current_id,
        "player_count": 2, "sequential_actions": True,
        "deck": list(CARDS), "ante": 1, "bet": 1,
        "showdown_reveals_both_cards": True, "fold_reveals_cards": False,
        "generation": {"base_seed": seed, "question_seed": question_seed},
        "hands": game_hands,
    }
    action = {
        "task_id": TASK_ID, "question_id": current_id,
        "policy_version": POLICY_VERSION, "levels": list(LEVELS),
        "sampling_seed": sampling_seed,
        "best_response_model": "level_k_previous_level",
        "unreachable_infoset_rule": "uniform_legal_actions",
        "policies": serialize_policy(policies),
        "best_response_evidence": {str(level): evidence[level] for level in range(1, 6)},
        "hands": action_hands,
    }
    return game, action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--questions", type=int, nargs="+", choices=QUESTIONS,
                        default=list(QUESTIONS), help="Question numbers to generate")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing selected question files")
    args = parser.parse_args()
    numbers = sorted(set(args.questions))
    targets = [(ROOT / kind / f"{question_id(number)}.json")
               for kind in ("game", "action") for number in numbers]
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite:
        parser.error(f"Output already exists; pass --overwrite to replace it: {existing[0]}")

    generated = [(number, *build(args.seed, number)) for number in numbers]
    for kind in ("game", "action"):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    for number, game, action in generated:
        for kind, data in (("game", game), ("action", action)):
            target = ROOT / kind / f"{question_id(number)}.json"
            target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Generated {len(numbers)} G3 questions × {HAND_COUNT} hands "
          f"(base seed={args.seed}).")


if __name__ == "__main__":
    main()
