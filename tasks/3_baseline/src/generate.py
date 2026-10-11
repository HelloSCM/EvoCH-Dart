"""Generate direct-play baseline questions and hidden opponent action keys.

Run from any directory with ``python tasks/3_baseline/src/generate.py``.
Only this task's question/ and answer/ trees are written. G3 uses the runtime
renderer in poker_runtime.py because later decision points depend on LLM moves.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "tasks" / "3_baseline"
BENCHMARK = PROJECT / "benchmark"
sys.dont_write_bytecode = True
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

# Game mechanics only. No opponent policy, level definition, or sampled action.
RULES = {
    "g1": """G1: Two-player matrix game. You are Player 1. Both players choose simultaneously. Each cell of the payoff matrix is (Player 1 payoff, Player 2 payoff); rows are Player 1 actions and columns are Player 2 actions. Higher payoff is better. The complete current matrix is visible before you act.""",
    "g2": """G2: Two-player gap-bonus number choice. You are Player 1. Both players simultaneously choose an integer in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive bonus B=U-L+10. Higher payoff is better.""",
    "g3": """G3: Two-player Kuhn poker. You are Player 1. The deck has one J, one Q, and one K, ranked K > Q > J. Each player sees only their own card. Both ante 1. The first actor may check or bet. After a bet, the second actor may fold or call. After a check, the second actor may check or bet; if the second actor bets, the first may fold or call. A bet costs 1; no raises are allowed. Two checks or a call lead to a showdown. A fold ends the hand. A winner's net payoff is +1 after two checks or a fold and +2 after a called bet; the loser's payoff is the negative. The opponent's private card is unavailable before a showdown.""",
    "g4": """G4: Two-player Colonel Blotto. You are Player 1. Both players simultaneously allocate all N resources across M equally valued battlefields. An action is an ordered vector of M nonnegative integers summing to N. A battlefield is won by the larger allocation; a tie awards it to neither player. The player winning more battlefields receives +1, the other -1; an equal number of wins gives both 0.""",
    "g5": """G5: Two-player private-value auction. You are Player 1. Each round, both players independently draw an integer private value v uniformly from 1,...,K and see only their own value. Both simultaneously bid an integer b with 0 <= b < v. The higher bid wins the entire item and pays its bid. On a tie, each receives half the item and pays half their own bid. Net payoff is value of the share minus payment. The opponent's private value is unknown to you.""",
    "g6": """G6: Two-player common-value auction. You are Player 1. Each round, a common true value V is uniform over the integers 20,...,90. Both players independently draw an error uniformly from -10,...,10 and see only their own private signal s=V+error before bidding. Both simultaneously bid an integer from 0 to 100. The higher bid wins the entire item and pays its bid; on a tie, each gets half the item and pays half their bid. Net payoff is value of the share minus payment. The current V and the opponent's signal are unknown before bidding.""",
    "g7": """G7: Ten-player beauty contest. You are Player 1 against nine other players in fixed seats. All ten players simultaneously choose an integer in [L,U]. The target is p times the average of all ten choices, including your own. The player closest to the target receives 1; tied closest players split 1 equally. Higher reward is better.""",
    "g8": """G8: Four-player threshold public-goods game. You are Player 1 against three other players in fixed seats. Each player simultaneously contributes an integer in [0,U]. If total contributions reach threshold T, everyone receives a public reward of 6; otherwise no public reward is paid. Each player always pays their own contribution at 1 per unit. Your net payoff is received public reward minus your contribution.""",
}

COMMON = ("Choose your action for the current game situation. Use the game rules, "
          "the current information visible to you, and any past opponent actions "
          "shown below. The opponent's action for the current round is unknown "
          "when you choose. After thinking, output only one legal action in the "
          "specified final format, without explanation or other text.")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scorer(task_name: str):
    path = BENCHMARK / task_name / "score" / "score.py"
    spec = importlib.util.spec_from_file_location(f"baseline_{task_name}_score", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def public_setting(task: str, game: dict[str, Any], index: int) -> str:
    row = game["rounds"][index]
    if task == "g1":
        p1, p2 = game["player_1_actions"], game["player_2_actions"]
        lines = [f"  {own}: " + ", ".join(
            f"{other}=({row['payoff_matrix'][i][j][0]},{row['payoff_matrix'][i][j][1]})"
            for j, other in enumerate(p2)) for i, own in enumerate(p1)]
        return (f"Player 1 actions: {', '.join(p1)}; Player 2 actions: "
                f"{', '.join(p2)}. Payoff matrix:\n" + "\n".join(lines))
    if task == "g2":
        return f"L={row['range'][0]}, U={row['range'][1]}, d={row['d']}, B={row['bonus']}."
    if task == "g4":
        return f"M={row['battlefield_count']}, N={row['resources_per_player']}."
    if task == "g5":
        return f"K={game['setting']['value_limit']}."
    if task == "g6":
        return "The current true value V and the other player's signal are unknown before bidding."
    if task == "g7":
        return f"L={row['range'][0]}, U={row['range'][1]}, p={row['p']}."
    if task == "g8":
        return f"U={row['contribution_range'][1]}, T={row['threshold']}."
    raise ValueError(task)


def visible_state(task: str, game: dict[str, Any], index: int) -> str:
    setting = public_setting(task, game, index)
    row = game["rounds"][index]
    if task == "g5":
        setting += f" Your private value v={row['private_values']['player_1']}."
    elif task == "g6":
        setting += f" Your private signal s={row['private_signals']['player_1']}."
    return setting


def action_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":")) if isinstance(value, list) else str(value)


def final_format(task: str, game: dict[str, Any], index: int) -> tuple[str, str]:
    row = game["rounds"][index]
    if task == "g1":
        actions = game["player_1_actions"]
        return "one action label from " + ", ".join(actions), \
            "^(?:" + "|".join(re.escape(x) for x in actions) + ")$"
    if task == "g4":
        count = row["battlefield_count"]
        return (f"one compact JSON array of {count} nonnegative integers summing "
                f"to N={row['resources_per_player']}, without spaces",
                r"^\[\d+(?:,\d+){" + str(count - 1) + r"}\]$")
    if task == "g2":
        low, high = row["range"]
    elif task == "g5":
        low, high = 0, row["private_values"]["player_1"] - 1
    elif task == "g6":
        low, high = 0, 100
    elif task == "g7":
        low, high = row["range"]
    elif task == "g8":
        low, high = row["contribution_range"]
    else:
        raise ValueError(task)
    return f"one integer in [{low},{high}]", r"^\d+$"


def sampled_opponent(task: str, action: dict[str, Any], index: int,
                     profile: str) -> Any:
    row = action["rounds"][index]
    if task in ("g7", "g8"):
        return row["player_1"]["actions"][profile]
    return row["player_2"]["actions"][profile]


def seat_map_for(task: str, action: dict[str, Any], profile: str) -> dict[str, str]:
    if task not in ("g7", "g8"):
        return {}
    return scorer(TASK_NAMES[task]).public_seat_map(action, profile)


def opponent_text(task: str, move: Any, seat_map: dict[str, str]) -> str:
    if task == "g4":
        return f"Player 2 allocated {action_text(move)}."
    if task in ("g5", "g6"):
        return f"Player 2 bid {move}."
    if task in ("g7", "g8"):
        public = {seat_map[f"player_{i}"]: move[i - 2]
                  for i in range(2, len(move) + 2)}
        entries = ", ".join(f"Player {i}={public[f'player_{i}']}"
                            for i in range(2, len(move) + 2))
        return f"Opponent actions: {entries}."
    return f"Player 2 chose {move}."


def history_line(task: str, game: dict[str, Any], index: int,
                 move: Any, seat_map: dict[str, str]) -> str:
    if task == "g1":
        return (f"Past round {index + 1}: {visible_state(task, game, index)}\n"
                f"  {opponent_text(task, move, seat_map)}")
    if task == "g6":
        signal = game["rounds"][index]["private_signals"]["player_1"]
        return (f"Past round {index + 1}: Your private signal was s={signal}. "
                f"{opponent_text(task, move, seat_map)}")
    return (f"Past round {index + 1}: {visible_state(task, game, index)} "
            f"{opponent_text(task, move, seat_map)}")


def static_case(task: str, game: dict[str, Any], action: dict[str, Any],
                condition: str, profile: str, case_id: str) -> tuple[dict, dict]:
    history = []
    qturns, aturns = [], []
    seat_map = seat_map_for(task, action, profile)
    for index in range(len(game["rounds"])):
        state = visible_state(task, game, index)
        fmt, regex = final_format(task, game, index)
        prompt = (COMMON + "\n\n" + RULES[task] + "\n\n" +
                  ("Previous rounds (public settings and opponent actions only):\n" +
                   "\n\n".join(history) + "\n\n" if condition == "with_history" and history else "") +
                  f"Current round {index + 1}: {state}\n"
                  f"Choose Player 1's action. Final format: {fmt}.\n")
        qturns.append({"turn": index + 1, "source_round": index + 1,
                       "prompt": prompt, "final_regex": regex})
        move = sampled_opponent(task, action, index, profile)
        aturns.append({"turn": index + 1, "source_round": index + 1,
                       "opponent_action": move})
        if condition == "with_history":
            history.append(history_line(task, game, index, move, seat_map))
    question = {"case_id": case_id, "task_id": game["task_id"],
                "source_question_id": game["question_id"],
                "condition": condition, "focal_player": "player_1", "turns": qturns}
    answer = {"case_id": case_id, "task_id": game["task_id"],
              "source_question_id": game["question_id"],
              "condition": condition, "opponent_profile": profile,
              "opponent_levels_by_internal_seat":
                  (action["opponent_level_profiles"][profile] if task in ("g7", "g8")
                   else [int(profile)]),
              "public_seat_map": seat_map, "turns": aturns}
    return question, answer


def poker_case(game: dict[str, Any], action: dict[str, Any],
               condition: str, profile: str, case_id: str) -> tuple[dict, dict]:
    hands, answer_hands = [], []
    for hand, sampled in zip(game["hands"], action["hands"], strict=True):
        own_role = "first" if hand["first_player"] == "player_1" else "second"
        assert sampled["player_2"]["role"] != own_role
        hands.append({"hand": hand["hand"], "seat_balance_round":
                      hand["seat_balance_round"], "own_role": own_role,
                      "own_card": hand["cards"]["player_1"]})
        answer_hands.append({"hand": hand["hand"],
                             "opponent_card": hand["cards"]["player_2"],
                             "opponent_conditional_actions":
                                 sampled["player_2"]["actions"][profile]})
    question = {"case_id": case_id, "task_id": game["task_id"],
                "source_question_id": game["question_id"],
                "condition": condition, "focal_player": "player_1",
                "rules": RULES["g3"], "hands": hands,
                "prompt_generation": "src/poker_runtime.py:next_prompt"}
    answer = {"case_id": case_id, "task_id": game["task_id"],
              "source_question_id": game["question_id"],
              "condition": condition, "opponent_profile": profile,
              "hands": answer_hands}
    return question, answer


def profiles_for(task: str, action: dict[str, Any], condition: str,
                 fixed_level: int | None) -> list[str]:
    if fixed_level is not None:
        return [str(fixed_level)]
    if task in ("g7", "g8"):
        return list(action["opponent_level_profiles"])
    return [str(level) for level in range(6)]


def ordered_profiles(source_id: str, condition: str,
                     profiles: list[str]) -> list[str]:
    seed = int.from_bytes(hashlib.sha256(
        f"baseline-v1:{condition}:{source_id}".encode()).digest()[:8], "big")
    result = profiles.copy()
    random.Random(seed).shuffle(result)
    return result


def build() -> None:
    for folder in ["level0", "level1", "level2", "level3", "level4", "independent"]:
        condition = "independent" if folder == "independent" else "with_history"
        fixed_level = None if condition == "independent" else int(folder[-1])
        for name in ("question", "answer", "output", "result", "analysis"):
            (ROOT / folder / name).mkdir(parents=True, exist_ok=True)
        for task in TASK_NAMES:
            (ROOT / folder / "output" / task).mkdir(parents=True, exist_ok=True)
            (ROOT / folder / "result" / task).mkdir(parents=True, exist_ok=True)
        subtotal = 0
        for task, task_name in TASK_NAMES.items():
            qdir = ROOT / folder / "question" / task
            adir = ROOT / folder / "answer" / task
            qdir.mkdir(parents=True, exist_ok=True)
            adir.mkdir(parents=True, exist_ok=True)
            (qdir / "rules.md").write_text(RULES[task] + "\n", encoding="utf-8")
            template = (COMMON + "\n\n" + RULES[task] + "\n\n" +
                        ("{{history}}\n\n" if condition == "with_history" else "") +
                        "{{current_state}}\n{{final_format}}\n")
            (qdir / "template.md").write_text(template, encoding="utf-8")
            for game_path in sorted((BENCHMARK / task_name / "game").glob("*.json")):
                game = load(game_path)
                action = load(BENCHMARK / task_name / "action" / game_path.name)
                assert game["task_id"] == action["task_id"] == task_name
                assert game["question_id"] == action["question_id"]
                assert action["levels"] == list(range(6))
                if task == "g3":
                    visible = [{"hand": h["hand"], "seat_balance_round":
                                h["seat_balance_round"],
                                "own_role": ("first" if h["first_player"] == "player_1"
                                             else "second"),
                                "own_card": h["cards"]["player_1"]}
                               for h in game["hands"]]
                else:
                    visible = [{"round": i + 1,
                                "player_visible_state": visible_state(task, game, i)}
                               for i in range(len(game["rounds"]))]
                save(qdir / "original" / game_path.name,
                     {"source_question_id": game["question_id"],
                      "task_id": task_name, "game_rules": RULES[task],
                      "settings": visible})
                profiles = ordered_profiles(game["question_id"], condition,
                    profiles_for(task, action, condition, fixed_level))
                for number, profile in enumerate(profiles, start=1):
                    case_id = f"{game['question_id']}-C{number:02d}"
                    if task == "g3":
                        question, answer = poker_case(game, action, condition,
                                                      profile, case_id)
                    else:
                        question, answer = static_case(task, game, action,
                                                       condition, profile, case_id)
                    save(qdir / f"{case_id}.json", question)
                    save(adir / f"{case_id}.json", answer)
                    subtotal += 1
            print(f"{folder}/{task}: {subtotal} cumulative cases", flush=True)
        print(f"{folder}: {subtotal} cases", flush=True)


if __name__ == "__main__":
    build()
