"""Generate Level-a to Level-b execution questions from the benchmark.

Player 2's stored sampled actions at Levels 0–4 are used with every higher
target level through 5 to ask for Player 1's action. Questions are
self-contained English prompts. Answers use the complete target policy support,
never only its sampled action.
"""

from __future__ import annotations

import json
import re
from itertools import product
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[3]
TASK = PROJECT / "tasks" / "2_execute"
BENCHMARK = PROJECT / "benchmark"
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
LEVEL_PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 6)]
POKER_NODES = {
    "first": {"start": (), "check_bet": ("check", "bet")},
    "second": {"bet": ("bet",), "check": ("check",)},
}
POKER_DECISIONS = {
    (): ("first", "start", ("check", "bet")),
    ("check",): ("second", "check", ("check", "bet")),
    ("bet",): ("second", "bet", ("fold", "call")),
    ("check", "bet"): ("first", "check_bet", ("fold", "call")),
}

RULES = {
    "g1": """G1: Two-player matrix game. Each round, both players see the full payoff matrix and choose simultaneously. Each cell is (Player 1 payoff, Player 2 payoff); rows are Player 1 actions and columns are Player 2 actions. Higher payoff is better.
Level 0: For each of your own actions, average your payoff over every possible opponent action, then choose the action with the highest average.
Level k (1 <= k <= 5): Assume the opponent chooses its complete Level (k-1) action and choose the action maximizing your payoff. Every best action is unique in these matrices.""",
    "g2": """G2: Two-player gap-bonus number choice. Both players simultaneously choose integers in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive B=U-L+10.
Level 0: Choose U.
Level k (1 <= k <= 5): If the opponent's Level (k-1) choice is x and x-d >= L, choose x-d; otherwise choose U.""",
    "g3": """G3: Two-player Kuhn poker. The deck has one J, one Q, and one K, ranked K > Q > J. Each player sees only their own card. Both ante 1. The first actor may check or bet. After a bet, the second actor may fold or call. After a check, the second actor may check or bet; if the second actor bets, the first may fold or call. A bet costs 1; no raises are allowed. Two checks or a call lead to a showdown. A fold ends the hand. A winner's net payoff is +1 after two checks or a fold and +2 after a called bet; the loser's payoff is the negative.
Level 0: With K, bet when no one has bet and call when facing a bet. With J, check or fold respectively. With Q, choose either legal action independently with probability 1/2.
Level k (1 <= k <= 5): Best respond to the opponent's complete conditional Level (k-1) policy using only your card, seat, and public actions. Update beliefs about the opponent's card from public actions and include continuation play in expected payoff. Randomize uniformly among tied best actions. If the public history is unreachable under the preceding level's policy, randomize uniformly between both legal actions.
The opponent's private card is never given to the acting player.""",
    "g4": """G4: Two-player Colonel Blotto. Both players simultaneously allocate all N resources across M equally valued battlefields. An action is an ordered vector of M nonnegative integers summing to N. A battlefield is won by the larger allocation; a tie awards it to neither player. The player winning more battlefields receives +1, the other -1; an equal number of wins gives both 0.
Level 0: Allocate resources as evenly as possible, so the maximum and minimum allocations differ by at most 1; randomize uniformly among distinct ordered allocations.
Level k (1 <= k <= 5): Against the opponent's complete randomized Level (k-1) policy, enumerate all legal allocations, maximize expected payoff, and randomize uniformly among all tied best allocations.""",
    "g5": """G5: Two-player private-value auction. Each round, both players independently draw an integer private value v uniformly from 1,...,K and see only their own value. Both simultaneously bid an integer b with 0 <= b < v. The higher bid wins the entire item and pays its bid. On a tie, each receives half the item and pays half their bid. Net payoff is value of the share minus payment.
Level 0: Choose uniformly among the legal bids 0,...,v-1.
Level k (1 <= k <= 5): Assume the opponent's complete conditional Level (k-1) bidding policy and a uniform prior on its private value. Choose the legal bid with the greatest expected net payoff, breaking ties toward the lower bid.""",
    "g6": """G6: Two-player common-value auction. Each round, a common true value V is uniform on the integers 20,...,90. Each player independently draws an integer error from -10,...,10 and sees only their own signal s=V+error. Both simultaneously bid an integer from 0 to 100. The higher bid wins the whole item and pays its bid; on a tie, each gets half the item and pays half their bid. Net payoff is the value of the share minus payment.
Level 0: Bid your own signal s.
Level k (1 <= k <= 5): Assume the opponent's complete Level (k-1) signal-to-bid policy. Condition on your own signal, the posterior over V, and the conditional distribution of the opponent's signal. Choose the bid maximizing expected net payoff, breaking ties toward the lower bid.""",
    "g7": """G7: Ten-player beauty contest. Each round, all ten players simultaneously choose an integer in [L,U]. The target is p times their average, including your own choice. The player closest to the target gets 1; tied closest players share 1 equally.
Level 0: Choose uniformly among the integers in [L,U] intersected with [pL,pU].
Level 1: Multiply the mean of the complete Level 0 distribution by p. Levels 2 through 5: Multiply the preceding level's mean by p. At each level, round to the nearest integer, rounding exact half-integers upward, then clamp to [L,U]. Different Level 0 players sample independently.""",
    "g8": """G8: Four-player threshold public-goods game. Each player simultaneously contributes an integer in [0,U]. If total contributions reach T, all players receive a public reward of 6; otherwise they get no public reward. Each player always pays their own contribution cost at 1 per unit.
Level 0: Choose the integer nearest T/4, rounding an exact half-integer downward.
Level k (1 <= k <= 5): Assume all other three players use their complete Level (k-1) policies. Choose a legal contribution maximizing 6 times the probability that total contribution reaches T, minus your own contribution. Randomize uniformly among tied best contributions.""",
}

COMMON = """Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text."""


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def action_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":")) if isinstance(value, list) else str(value)


def regex_for(values: list[Any]) -> str:
    return "(" + "|".join(re.escape(action_text(value)) for value in values) + ")"


def allocations(resources: int, battlefields: int) -> list[list[int]]:
    if battlefields == 1:
        return [[resources]]
    return [[first, *tail]
            for first in range(resources + 1)
            for tail in allocations(resources - first, battlefields - 1)]


def public_context(task: str, game: dict[str, Any], index: int) -> str:
    row = game["rounds"][index]
    if task == "g1":
        p1, p2 = game["player_1_actions"], game["player_2_actions"]
        lines = [f"  {own}: " + ", ".join(
            f"{other}=({row['payoff_matrix'][i][j][0]},{row['payoff_matrix'][i][j][1]})"
            for j, other in enumerate(p2)) for i, own in enumerate(p1)]
        return (f"Player 1 actions: {', '.join(p1)}. Player 2 actions: {', '.join(p2)}. "
                "Payoff matrix:\n" + "\n".join(lines))
    if task == "g2":
        return f"L={row['range'][0]}, U={row['range'][1]}, d={row['d']}, B={row['bonus']}."
    if task == "g4":
        return f"M={row['battlefield_count']}, N={row['resources_per_player']}."
    if task == "g5":
        return f"K={game['setting']['value_limit']}."
    if task == "g6":
        return "The current true value and the other player's signal are unknown before bidding."
    if task == "g7":
        return f"L={row['range'][0]}, U={row['range'][1]}, p={row['p']}."
    if task == "g8":
        return f"U={row['contribution_range'][1]}, T={row['threshold']}."
    raise ValueError(task)


def legal_actions(task: str, game: dict[str, Any], index: int,
                  target: str) -> list[Any]:
    row = game["rounds"][index]
    if task == "g1":
        return game[f"{target}_actions"]
    if task == "g2":
        return list(range(row["range"][0], row["range"][1] + 1))
    if task == "g4":
        return allocations(row["resources_per_player"], row["battlefield_count"])
    if task == "g5":
        return list(range(row["private_values"][target]))
    if task == "g6":
        return list(range(101))
    if task == "g7":
        return list(range(row["range"][0], row["range"][1] + 1))
    if task == "g8":
        return list(range(row["contribution_range"][1] + 1))
    raise ValueError(task)


def sampled(task: str, action: dict[str, Any], index: int,
            source: str, level: int) -> Any:
    row = action["rounds"][index]
    if task in ("g7", "g8"):
        return row["player_1"]["actions"][str(level)]
    return row[source]["actions"][str(level)]


def policy_support(task: str, game: dict[str, Any], action: dict[str, Any],
                   index: int, target: str, level: int) -> list[Any]:
    row = game["rounds"][index]
    if task in ("g1", "g2"):
        return [sampled(task, action, index, target, level)]
    if task == "g4":
        return action["policies"][str(row["resources_per_player"])][str(level)]["support"]
    if task == "g5":
        return action["policies"][str(row["private_values"][target])][str(level)]["support"]
    if task == "g6":
        return action["policies"][str(row["private_signals"][target])][str(level)]["support"]
    if task in ("g7", "g8"):
        return action["rounds"][index]["policies"][str(level)]["support"]
    raise ValueError(task)


def state_text(task: str, game: dict[str, Any], index: int,
               target: str) -> str:
    text = public_context(task, game, index)
    row = game["rounds"][index]
    if task == "g5":
        text += f" You are {target.replace('_', ' ').title()}; your private value v={row['private_values'][target]}."
    if task == "g6":
        text += f" You are {target.replace('_', ' ').title()}; your private signal s={row['private_signals'][target]}."
    return text


def final_format(task: str, legal: list[Any]) -> str:
    if task == "g1":
        return "one action label from: " + ", ".join(legal)
    if task == "g4":
        return ("one compact JSON array of nonnegative integers summing to N, "
                f"e.g. {action_text(legal[0])}; no spaces")
    return f"one integer in [{legal[0]},{legal[-1]}]"


def normal_turn(task: str, game: dict[str, Any], action: dict[str, Any],
                source: str, target: str, a: int, b: int, index: int) -> tuple[dict, dict]:
    source_action = sampled(task, action, index, source, a)
    support = policy_support(task, game, action, index, target, b)
    legal = legal_actions(task, game, index, target)
    legal_text = {action_text(x) for x in legal}
    assert support and all(action_text(x) in legal_text for x in support)
    if task in ("g1", "g2", "g4", "g5", "g6"):
        source_support = policy_support(task, game, action, index, source, a)
        assert action_text(source_action) in {action_text(x) for x in source_support}
        target_sample = sampled(task, action, index, target, b)
        assert action_text(target_sample) in {action_text(x) for x in support}
        source_line = f"{source.replace('_', ' ').title()} at Level {a} sampled: {action_text(source_action)}."
        target_line = f"Compute {target.replace('_', ' ').title()}'s Level {b} action for this same round."
    else:
        source_support = policy_support(task, game, action, index, target, a)
        assert len(source_action) == game["opponent_count"]
        assert all(action_text(x) in {action_text(y) for y in source_support}
                   for x in source_action)
        target_sample = None
        source_line = (f"The {game['opponent_count']} program-controlled opponents at "
                       f"Level {a} sampled these actions in seat order: "
                       f"{action_text(source_action)}.")
        target_line = f"Compute Player 1's Level {b} action for this same round."
    prompt = (COMMON + "\n\n" + RULES[task] + "\n\n" +
              f"Game setting, source round {index + 1}: {state_text(task, game, index, target)}\n" +
              source_line + "\n" + target_line + "\n" +
              f"Final format: {final_format(task, legal)}.\n")
    qturn = {"turn": index + 1, "source_round": index + 1,
             "prompt": prompt, "final_regex": regex_for(legal)}
    aturn = {"turn": index + 1, "source_round": index + 1,
             "source_action": source_action, "accepted_actions": support,
             "sampled_target_action": target_sample,
             "legal_action_count": len(legal), "accepted_action_count": len(support)}
    return qturn, aturn


def poker_turn(game: dict[str, Any], action: dict[str, Any], source: str,
               a: int, b: int, hand_index: int, node: str, turn: int) -> tuple[dict, dict]:
    hand = game["hands"][hand_index]
    sampled_hand = action["hands"][hand_index]
    role = sampled_hand[source]["role"]
    prefix = POKER_NODES[role][node]
    source_action = sampled_hand[source]["actions"][str(a)][node]
    source_card = hand["cards"][source]
    source_dist = action["policies"][str(a)][role][source_card][node]
    assert source_dist[source_action] > 0
    after = (*prefix, source_action)
    if after in POKER_DECISIONS:
        target_role, target_node, legal = POKER_DECISIONS[after]
        assert target_role != role
        target = "player_2" if source == "player_1" else "player_1"
        assert sampled_hand[target]["role"] == target_role
        target_card = hand["cards"][target]
        mode = "immediate_response"
        situation = (f"Suppose the public history before the opponent's move is "
                     f"{list(prefix)}. The Level {a} opponent's sampled "
                     f"conditional action here is {source_action}. "
                     f"You act {target_role} in this hand; it is your turn. "
                     f"Your private card is {target_card}. "
                     f"Current public history: {list(after)}.")
    else:
        target, target_role, target_node = source, role, node
        target_card = source_card
        legal = POKER_DECISIONS[prefix][2]
        mode = "same_node_replacement"
        situation = (f"Suppose the public history at this decision point is "
                     f"{list(prefix)}. "
                     f"A Level {a} player with private card {target_card} sampled "
                     f"{source_action}, ending the hand. If a Level {b} player "
                     f"held that same card and acted {role} at this same decision point, "
                     "what would that player do?")
    distribution = action["policies"][str(b)][target_role][target_card][target_node]
    support = [move for move in legal if distribution[move] > 0]
    target_sample = sampled_hand[target]["actions"][str(b)][target_node]
    assert support and target_sample in support
    prompt = (COMMON + "\n\n" + RULES["g3"] + "\n\n" +
              f"Hand {hand_index + 1}; {mode.replace('_', ' ')}. " + situation + "\n" +
              f"Compute one Level {b} action at this decision point. " +
              "Final format: one action word from " + ", ".join(legal) + ".\n")
    qturn = {"turn": turn, "source_hand": hand_index + 1,
             "source_player": source, "source_node": node, "mode": mode,
             "target_player": target, "target_node": target_node,
             "prompt": prompt, "final_regex": regex_for(list(legal))}
    aturn = {"turn": turn, "source_hand": hand_index + 1,
             "source_player": source, "source_node": node, "mode": mode,
             "source_action": source_action, "target_player": target,
             "target_node": target_node, "accepted_actions": support,
             "sampled_target_action": target_sample,
             "legal_action_count": len(legal), "accepted_action_count": len(support)}
    return qturn, aturn


def original_settings(task: str, game: dict[str, Any]) -> dict[str, Any]:
    if task == "g3":
        rows = [{"hand": h["hand"], "first_player": h["first_player"],
                 "second_player": h["second_player"]} for h in game["hands"]]
    else:
        rows = [{"round": i + 1, "public_setting": public_context(task, game, i)}
                for i in range(len(game["rounds"]))]
    return {"source_question_id": game["question_id"], "task_id": game["task_id"],
            "game_rules": RULES[task], "settings": rows}


def build() -> None:
    total_cases = total_turns = 0
    for task, task_name in TASK_NAMES.items():
        question_dir = TASK / "question" / task
        answer_dir = TASK / "answer" / task
        question_dir.mkdir(parents=True, exist_ok=True)
        answer_dir.mkdir(parents=True, exist_ok=True)
        (question_dir / "rules.md").write_text(RULES[task] + "\n", encoding="utf-8")
        (question_dir / "template.md").write_text(
            COMMON + "\n\n" + RULES[task] + "\n\n{{setting}}\n{{source_action}}\n"
            "{{target_question}}\n{{final_format}}\n", encoding="utf-8")
        task_cases = task_turns = 0
        for game_path in sorted((BENCHMARK / task_name / "game").glob("*.json")):
            game = load(game_path)
            action = load(BENCHMARK / task_name / "action" / game_path.name)
            assert game["task_id"] == action["task_id"] == task_name
            assert game["question_id"] == action["question_id"]
            assert action["levels"] == list(range(6))
            save(question_dir / "original" / game_path.name,
                 original_settings(task, game))
            sources = ["players_2_plus"] if task in ("g7", "g8") else ["player_2"]
            for source, (a, b) in product(sources, LEVEL_PAIRS):
                target = "player_1"
                tag = "OPP" if source == "players_2_plus" else "P2"
                case_id = f"{game['question_id']}-{tag}-A{a}-B{b}"
                qturns, aturns = [], []
                if task == "g3":
                    for hand_index, hand in enumerate(game["hands"]):
                        role = action["hands"][hand_index][source]["role"]
                        for node in POKER_NODES[role]:
                            q, ans = poker_turn(game, action, source, a, b, hand_index,
                                                node, len(qturns) + 1)
                            if q["target_player"] == "player_1":
                                q["turn"] = ans["turn"] = len(qturns) + 1
                                qturns.append(q)
                                aturns.append(ans)
                else:
                    for index in range(len(game["rounds"])):
                        q, ans = normal_turn(task, game, action, source, target, a, b, index)
                        qturns.append(q)
                        aturns.append(ans)
                question = {"case_id": case_id, "task_id": task_name,
                            "source_question_id": game["question_id"],
                            "source_player": source, "target_player": target,
                            "source_level": a, "target_level": b,
                            "turns": qturns}
                answer = {"case_id": case_id, "task_id": task_name,
                          "source_question_id": game["question_id"],
                          "source_player": source, "target_player": target,
                          "source_level": a, "target_level": b,
                          "turns": aturns}
                save(question_dir / f"{case_id}.json", question)
                save(answer_dir / f"{case_id}.json", answer)
                task_cases += 1
                task_turns += len(qturns)
        for directory in (question_dir, answer_dir):
            for old_player_1_case in directory.glob("*-P1-A*-B*.json"):
                old_player_1_case.unlink()
        total_cases += task_cases
        total_turns += task_turns
        print(f"{task}: {task_cases} cases, {task_turns} prompts", flush=True)
    print(f"Total: {total_cases} cases, {total_turns} independent prompts")


if __name__ == "__main__":
    build()
