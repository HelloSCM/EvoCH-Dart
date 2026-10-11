"""Build player-facing cognitive-level prediction questions from the benchmark.

Only question/ and answer/ are written. Each case fixes one opponent level and
contains ten independent, cumulative-history prompts. English game rules and
original player-visible settings are saved alongside the cases. Run from any
directory:

    python /data/scm/research/evo_ch/tasks/1_predict/question/generate.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[3]
TASK = PROJECT / "tasks" / "1_predict"
BENCHMARK = PROJECT / "benchmark"
sys.dont_write_bytecode = True  # Import the benchmark scorer without writing there.
TASK_NAMES = {
    "g1": "G1_matrix_game",
    "g2": "G2_gap_bonus_number_choice",
    "g3": "G3_kuhn_poker",
    "g4": "G4_colonel_blotto",
    "g5": "G5_private_value_auction",
    "g6": "G6_common_value_auction",
    "g7": "G7_beauty_contest",
    "g8": "G8_threshold_public_goods",
}

COMMON = """Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.
"""

RULES = {
    "g1": """G1: Two-player matrix game. You observe Player 2 and predict that player's level. Both players see the complete payoff matrix for the round and act simultaneously. Each cell is (Player 1 payoff, Player 2 payoff); rows are Player 1's actions and columns are Player 2's actions. Higher payoff is better.
Level 0: For each of your own actions, average your payoff over all possible opponent actions; choose the action with the highest average payoff.
Level k (1 <= k <= 5): Assume the opponent chooses its Level (k-1) action and choose the action that maximizes your own payoff. The best action at every level is unique in each round.""",
    "g2": """G2: Two-player gap-bonus number choice. You observe Player 2 and predict that player's level. Each player simultaneously chooses an integer in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive bonus B=U-L+10. Each round's L, U, d, and B are shown; realized payoffs are not.
Level 0: Choose U.
Level k (1 <= k <= 5): If the opponent's Level (k-1) choice is x and x-d >= L, choose x-d; otherwise choose U.""",
    "g3": """G3: Two-player Kuhn poker. You are Player 1 and follow the Level 0 policy below. Observe Player 2 and predict that player's level. Each observation round contains two independently dealt hands, with each player acting first once. At the start of each hand, both players ante 1. The deck has one each of J, Q, and K, ranked K > Q > J; each player sees only their own card. Without a prior bet, the player to act may check or bet; facing a bet, the player may fold or call. A bet costs 1 and raises are not allowed. Two checks or a call lead to a showdown. Both private cards are revealed only at showdown; a fold reveals neither card. The action order is shown below. A winner's net payoff is +1 after two checks or a fold, and +2 after a bet is called; the loser's net payoff is the negative. Realized payoffs are not shown as feedback.
Level 0: With K, bet when there is no bet and call when facing a bet. With J, check when there is no bet and fold when facing a bet. With Q, choose either legal action independently with probability 1/2.
Level k (1 <= k <= 5): Take a best response to the opponent's complete conditional Level (k-1) policy. Use only your own card, seat, and public actions to update beliefs about the opponent's card. Randomize equally among tied best actions. At a decision point unreachable under the preceding level's policy, randomize equally between the two legal actions.
"Your private card" in the observations means Player 1's card. Player 2's card is hidden unless there is a showdown.""",
    "g4": """G4: Two-player Colonel Blotto. You observe Player 2 and predict that player's level. Each round, both players simultaneously allocate all N resources across M equally valued battlefields. An action is an ordered vector of M nonnegative integers summing to N. A player wins a battlefield by allocating more there; a tie gives that battlefield to neither player. The player winning more battlefields gets net payoff +1 and the other gets -1; if they win the same number, both get 0. Realized payoffs are not shown.
Level 0: Allocate N as evenly as possible, so allocations differ by at most 1 across battlefields; choose uniformly among distinct ordered allocations.
Level k (1 <= k <= 5): Assume the opponent uses its complete randomized Level (k-1) policy. Enumerate all legal allocations, maximize expected payoff, and choose uniformly among tied best allocations.""",
    "g5": """G5: Two-player private-value auction. You are Player 1. Observe Player 2's bids and predict that player's level. In each round, each player independently draws an integer private value v uniformly from [1,K] and sees only their own value. Both simultaneously bid an integer b with 0 <= b < v. The higher bidder gets the whole item and pays their own bid. On a tie, each receives half an item and pays half their own bid. Bids are revealed after the round; the opponent's value and realized payoffs are hidden.
Level 0: Choose uniformly among all legal bids 0,...,v-1.
Level k (1 <= k <= 5): Assume the opponent's complete conditional Level (k-1) bidding policy and a uniform prior over the opponent's value. Choose a legal bid that maximizes your expected net payoff; choose the lower bid on a tie.""",
    "g6": """G6: Two-player common-value auction. You are Player 1. Observe Player 2's bids and predict that player's level. In each round, the common true value V is drawn uniformly from the integers 20,...,90. Each player independently draws an integer error epsilon uniformly from -10,...,10 and sees only their own private signal s=V+epsilon before bidding. Both simultaneously bid an integer from 0 to 100; a bid need not be below the signal. The higher bidder gets the whole item and pays their own bid. On a tie, each receives half an item and pays half their own bid. Both bids and V are revealed after the round; the opponent's signal, error, and realized payoffs are hidden.
Level 0: Bid your signal s.
Level k (1 <= k <= 5): Assume the opponent uses its complete Level (k-1) signal-to-bid policy. Given your own signal, the posterior over V, and the conditional distribution of the opponent's signal, choose the bid that maximizes expected net payoff; choose the lower bid on a tie.""",
    "g7": """G7: Ten-player beauty contest. You observe nine program-controlled opponents in fixed seats. All nine share one unknown cognitive level throughout this case; predict that shared level. Each round, all ten players simultaneously choose an integer in [L,U]. The target is p times the average of all ten numbers, including your own. The player closest to the target receives 1; tied closest players split 1 equally and others receive 0. Realized payoffs are not shown.
Level 0: Choose uniformly among all integers in the intersection of [L,U] and [pL,pU].
Level 1: Multiply the mean of the complete Level 0 distribution by p. Levels 2 through 5: Multiply the preceding level's mean by p. At each level, round to the nearest integer, rounding exact half-integers upward, then clamp to [L,U]. Random samples of different Level 0 opponents are independent within a round.""",
    "g8": """G8: Four-player threshold public-goods game. You observe three program-controlled opponents in fixed seats. All three share one unknown cognitive level throughout this case; predict that shared level. Each round, each player simultaneously contributes an integer in [0,U]. If total contributions reach threshold T, everyone receives a public reward of 6; otherwise no public reward is paid. Each player always pays the cost of their own contribution, at 1 per unit. Realized net payoffs are not shown.
Level 0: Choose the integer nearest T/4, rounding an exact half-integer downward.
Level k (1 <= k <= 5): Assume the other three players use their complete Level (k-1) policies. Choose a legal contribution maximizing 6 times the probability that the total reaches T, minus your own contribution. Randomize uniformly among tied best contributions.""",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_score_module(task_name: str):
    path = BENCHMARK / task_name / "score" / "score.py"
    spec = importlib.util.spec_from_file_location(f"predict_{task_name}_score", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selected_rounds(game: dict[str, Any], task: str) -> list[int]:
    if task == "g3":
        assert len(game["hands"]) == 20
        return list(range(1, 11))  # Ten seat-balanced pairs.
    if task == "g4":
        assert len(game["rounds"]) == 15
        if game["battlefield_count"] == 3:
            return list(range(1, 11))
        if game["battlefield_count"] == 4:
            return [*range(1, 6), *range(11, 16)]
        raise ValueError("Unexpected G4 battlefield count")
    assert len(game["rounds"]) == 10
    return list(range(1, 11))


def original_round_context(task: str, game: dict[str, Any], original_round: int) -> str:
    """English, player-visible scenario data without opponent actions or secrets."""
    if task == "g3":
        hands = []
        for hand_number in (2 * original_round - 1, 2 * original_round):
            hand = game["hands"][hand_number - 1]
            seat = "first" if hand["first_player"] == "player_1" else "second"
            hands.append(
                f"Hand {hand_number}: You act {seat}; your private card is "
                f"{hand['cards']['player_1']}."
            )
        return " ".join(hands)

    row = game["rounds"][original_round - 1]
    if task == "g1":
        p1 = game["player_1_actions"]
        p2 = game["player_2_actions"]
        matrix_lines = [
            f"  {p1[i]}: " + ", ".join(
                f"{p2[j]}=({pair[0]},{pair[1]})"
                for j, pair in enumerate(row["payoff_matrix"][i])
            ) for i in range(len(p1))
        ]
        return (f"Player 1 actions: {', '.join(p1)}; Player 2 actions: "
                f"{', '.join(p2)}. Payoff matrix:\n" + "\n".join(matrix_lines))
    if task == "g2":
        return (f"L={row['range'][0]}, U={row['range'][1]}, "
                f"d={row['d']}, B={row['bonus']}.")
    if task == "g4":
        return f"M={row['battlefield_count']}, N={row['resources_per_player']}."
    if task == "g5":
        return (f"K={game['setting']['value_limit']}; your private value "
                f"v={row['private_values']['player_1']}.")
    if task == "g6":
        return (f"Your private signal s={row['private_signals']['player_1']}; "
                f"true value V={row['true_value']} is revealed after the round.")
    if task == "g7":
        return f"L={row['range'][0]}, U={row['range'][1]}, p={row['p']}."
    if task == "g8":
        return (f"U={row['contribution_range'][1]}, "
                f"T={row['threshold']}.")
    raise ValueError(task)


def record_lines(task: str, game: dict[str, Any], action: dict[str, Any],
                 level: int, rounds: list[int], score_module: Any | None) -> list[str]:
    lines = []
    played_hands = (score_module.score_levels(game, action, 0, level)["hands"]
                    if task == "g3" else None)
    for observed_round, original_round in enumerate(rounds, start=1):
        if task == "g3":
            assert played_hands is not None
            # Focal player 1 always follows benchmark Level 0. Opponent 2 has
            # the fixed candidate level. Only actual reachable nodes are shown.
            hand_lines = []
            for hand_number in (2 * original_round - 1, 2 * original_round):
                played = played_hands[hand_number - 1]
                hand = game["hands"][hand_number - 1]
                own_role = "first" if hand["first_player"] == "player_1" else "second"
                public_actions = " -> ".join(
                    f"{'you' if event['player'] == 'player_1' else 'opponent'}:{event['action']}"
                    for event in played["events"]
                )
                cards = (f"; showdown cards: you={played['revealed_cards']['player_1']}, "
                         f"opponent={played['revealed_cards']['player_2']}"
                         if played["showdown"] else "; fold: no cards revealed")
                hand_lines.append(
                    f"  Hand {hand_number} (you act {own_role}; "
                    f"your private card {hand['cards']['player_1']}): "
                    f"{public_actions}{cards}"
                )
            lines.append(f"Observation round {observed_round} (two hands):\n" + "\n".join(hand_lines))
            continue

        row = game["rounds"][original_round - 1]
        observed = f"Observation round {observed_round}"
        if task == "g1":
            move = action["rounds"][original_round - 1]["player_2"]["actions"][str(level)]
            lines.append(f"{observed}: {original_round_context(task, game, original_round)}"
                         f"\n  Player 2 chose: {move}")
        elif task == "g2":
            move = action["rounds"][original_round - 1]["player_2"]["actions"][str(level)]
            lines.append(f"{observed}: {original_round_context(task, game, original_round)} "
                         f"Player 2 chose: {move}.")
        elif task == "g4":
            move = action["rounds"][original_round - 1]["player_2"]["actions"][str(level)]
            lines.append(f"{observed}: {original_round_context(task, game, original_round)} "
                         f"Player 2 allocated: {move}.")
        elif task == "g5":
            move = action["rounds"][original_round - 1]["player_2"]["actions"][str(level)]
            lines.append(f"{observed}: {original_round_context(task, game, original_round)} "
                         f"Opponent bid: {move}.")
        elif task == "g6":
            move = action["rounds"][original_round - 1]["player_2"]["actions"][str(level)]
            lines.append(f"{observed}: Your private signal s="
                         f"{row['private_signals']['player_1']}; opponent bid: {move}; "
                         f"true value V={row['true_value']} revealed after the round.")
        elif task in ("g7", "g8"):
            moves = action["rounds"][original_round - 1]["player_1"]["actions"][str(level)]
            seats = [f"Player {i}={move}" for i, move in enumerate(moves, start=2)]
            lines.append(f"{observed}: {original_round_context(task, game, original_round)} "
                         "Opponent actions: " + ", ".join(seats) + ".")
        else:
            raise ValueError(task)
    return lines


def signature(task: str, game: dict[str, Any], action: dict[str, Any],
              level: int, rounds: list[int]) -> str:
    """Full conditional strategy on the selected ten-round setting, not draws."""
    key = str(level)
    if task in ("g1", "g2"):
        value = [action["rounds"][r - 1]["player_2"]["actions"][key] for r in rounds]
    elif task == "g3":
        value = action["policies"][key]  # Both seats, all cards and public nodes.
    elif task == "g4":
        resources = sorted({game["rounds"][r - 1]["resources_per_player"] for r in rounds})
        value = [
            {"support": action["policies"][str(n)][key]["support"],
             "probability_per_action": action["policies"][str(n)][key]["probability_per_action"]}
            for n in resources
        ]
    elif task in ("g5", "g6"):
        value = [
            {"support": row[key]["support"],
             "probability_per_action": row[key]["probability_per_action"]}
            for _, row in sorted(action["policies"].items(), key=lambda item: int(item[0]))
        ]
    elif task in ("g7", "g8"):
        value = [
            {"support": action["rounds"][r - 1]["policies"][key]["support"],
             "probability_per_action": action["rounds"][r - 1]["policies"][key]["probability_per_action"]}
            for r in rounds
        ]
    else:
        raise ValueError(task)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def case_order(source_id: str) -> list[int]:
    seed = int.from_bytes(hashlib.sha256(f"predict-v1:{source_id}".encode()).digest()[:8], "big")
    values = list(range(6))
    random.Random(seed).shuffle(values)
    return values


def build() -> None:
    count = 0
    score_module = load_score_module(TASK_NAMES["g3"])
    for task, task_name in TASK_NAMES.items():
        question_dir = TASK / "question" / task
        answer_dir = TASK / "answer" / task
        question_dir.mkdir(parents=True, exist_ok=True)
        answer_dir.mkdir(parents=True, exist_ok=True)
        (question_dir / "rules.md").write_text(RULES[task] + "\n", encoding="utf-8")
        template = COMMON + "\n" + RULES[task] + "\n\nObservations through the current round:\n{{history}}\n"
        (question_dir / "template.md").write_text(template, encoding="utf-8")
        game_dir = BENCHMARK / task_name / "game"
        for game_path in sorted(game_dir.glob("*.json")):
            game = load_json(game_path)
            action = load_json(BENCHMARK / task_name / "action" / game_path.name)
            assert game["task_id"] == action["task_id"] == task_name
            assert game["question_id"] == action["question_id"]
            assert action["levels"] == list(range(6))
            rounds = selected_rounds(game, task)
            assert len(rounds) == 10
            original = {
                "source_question_id": game["question_id"],
                "task_id": task_name,
                "game_rules": RULES[task],
                "rounds": [
                    {
                        "observation_round": observed_round,
                        "source_round": original_round,
                        "player_visible_setting": original_round_context(task, game, original_round),
                    }
                    for observed_round, original_round in enumerate(rounds, start=1)
                ],
            }
            write_json(question_dir / "original" / game_path.name, original)
            signatures = {level: signature(task, game, action, level, rounds) for level in range(6)}
            for case_number, level in enumerate(case_order(game["question_id"]), start=1):
                case_id = f"{game['question_id']}-C{case_number:02d}"
                observations = record_lines(task, game, action, level, rounds,
                                            score_module if task == "g3" else None)
                assert len(observations) == 10
                prompts = []
                for turn in range(1, 11):
                    prompts.append({
                        "turn": turn,
                        "source_round": rounds[turn - 1],
                        "prompt": template.replace("{{history}}", "\n\n".join(observations[:turn])),
                    })
                question = {
                    "case_id": case_id,
                    "task_id": task_name,
                    "source_question_id": game["question_id"],
                    "observed_player": "player_2" if task not in ("g7", "g8") else "players_2_plus",
                    "turns": prompts,
                }
                answer = {
                    "case_id": case_id,
                    "task_id": task_name,
                    "source_question_id": game["question_id"],
                    "gold_level": level,
                    "accepted_levels": [other for other in range(6)
                                        if signatures[other] == signatures[level]],
                    "equivalence_basis": "identical complete conditional strategies on the selected ten observations",
                    "turn_count": 10,
                }
                write_json(question_dir / f"{case_id}.json", question)
                write_json(answer_dir / f"{case_id}.json", answer)
                count += 1
        print(f"{task}: {len(list(question_dir.glob('*.json')))} cases")
    print(f"Total: {count} cases, {count * 10} independent prefix prompts")


if __name__ == "__main__":
    build()
