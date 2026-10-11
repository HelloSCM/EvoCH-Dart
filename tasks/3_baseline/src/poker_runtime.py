"""Render the next G3 baseline prompt from a live Kuhn poker hand.

Only a nonterminal result's ``prompt`` is sent to the LLM. The hidden answer
object is used internally to play the opponent at reached decision nodes. To
continue a hand, append the LLM's legal action to the returned
``public_history`` and call next_prompt again. A terminal result retains the
complete public history for the benchmark's score_hand function.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence


PROJECT = Path(__file__).resolve().parents[3]
SCORE_PATH = PROJECT / "benchmark" / "G3_kuhn_poker" / "score" / "score.py"
sys.dont_write_bytecode = True


@lru_cache(maxsize=1)
def _score_module():
    spec = importlib.util.spec_from_file_location("baseline_g3_score", SCORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SCORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_case(question: dict[str, Any], answer: dict[str, Any],
                game: dict[str, Any]) -> None:
    if (question["case_id"] != answer["case_id"] or
        not question["task_id"] == answer["task_id"] == game["task_id"] or
        not question["source_question_id"] == answer["source_question_id"] == game["question_id"]):
        raise ValueError("G3 question, answer and game do not match")
    if len(question["hands"]) != len(answer["hands"]) != len(game["hands"]):
        raise ValueError("G3 hand counts do not match")


def _past_hand_lines(question: dict[str, Any], game: dict[str, Any],
                     completed_histories: Sequence[Sequence[str]],
                     score: Any) -> list[str]:
    node_text = {"start": "at the opening decision",
                 "check": "after the opening check",
                 "bet": "facing an opening bet",
                 "check_bet": "after a check and a bet"}
    lines = []
    for hand_number, actions in enumerate(completed_histories, start=1):
        hand = question["hands"][hand_number - 1]
        result = score.score_hand(game, hand_number, actions)
        observed = [f"{node_text[event['node']]}: {event['action']}"
                    for event in result["events"]
                    if event["player"] == "player_2"]
        lines.append(
            f"Past hand {hand_number} (you acted {hand['own_role']}; "
            f"your card was {hand['own_card']}): opponent actions " +
            ("; ".join(observed) if observed else "none") + "."
        )
    return lines


def next_prompt(question: dict[str, Any], answer: dict[str, Any],
                game: dict[str, Any], hand_number: int,
                public_history: Sequence[str] = (),
                completed_histories: Sequence[Sequence[str]] = ()) -> dict[str, Any]:
    """Advance sampled opponent moves and return the next Player 1 prompt.

    ``public_history`` is the current hand's actual public action sequence.
    Historical cases require all earlier completed hands in order. Independent
    cases require none. The result contains the updated public history, which
    the caller must use before adding the LLM's next action.
    """
    _check_case(question, answer, game)
    if type(hand_number) is not int or not 1 <= hand_number <= len(question["hands"]):
        raise ValueError("Invalid hand number")
    condition = question["condition"]
    if condition == "with_history":
        if len(completed_histories) != hand_number - 1:
            raise ValueError("Historical G3 prompt requires all preceding hands")
    elif condition == "independent":
        if completed_histories:
            raise ValueError("Independent G3 prompt cannot include earlier hands")
    else:
        raise ValueError("Unknown baseline condition")
    score = _score_module()
    history = list(public_history)
    private = question["hands"][hand_number - 1]
    hidden = answer["hands"][hand_number - 1]
    if private["hand"] != hidden["hand"] != hand_number:
        raise ValueError("G3 hand number mismatch")
    while True:
        decision = score.next_decision(game, hand_number, history)
        if decision is None:
            return {"hand": hand_number, "terminal": True,
                    "public_history": history, "prompt": None}
        if decision["player"] == "player_1":
            break
        opponent_move = hidden["opponent_conditional_actions"][decision["node"]]
        if opponent_move not in decision["legal_actions"]:
            raise ValueError("Hidden opponent action is illegal at reached node")
        history.append(opponent_move)
    past = _past_hand_lines(question, game, completed_histories, score) if condition == "with_history" else []
    history_text = " -> ".join(history) if history else "none"
    legal = decision["legal_actions"]
    prompt = (
        "Choose your action at this decision point. Use the game rules and "
        "the information visible to you. After thinking, output only one legal "
        "action word, without explanation or other text.\n\n" +
        question["rules"] + "\n\n" +
        ("Previous completed hands (visible settings and opponent actions only):\n" +
         "\n".join(past) + "\n\n" if past else "") +
        f"Current hand {hand_number}: You act {private['own_role']}; "
        f"your private card is {private['own_card']}.\n"
        f"Current hand public actions so far: {history_text}.\n"
        f"Legal actions now: {', '.join(legal)}.\n"
        f"Final format: one action word from {', '.join(legal)}.\n"
    )
    return {"hand": hand_number, "terminal": False, "node": decision["node"],
            "public_history": history, "legal_actions": legal,
            "prompt": prompt, "final_regex": "^(?:" + "|".join(legal) + ")$"}


def load_case(folder: str, case_id: str) -> tuple[dict, dict, dict]:
    """Load matching generated data and benchmark game for a G3 case."""
    if folder not in {"level0", "level1", "level2", "level3", "level4", "independent"}:
        raise ValueError("Unknown baseline folder")
    root = PROJECT / "tasks" / "3_baseline" / folder
    question = json.loads((root / "question" / "g3" / f"{case_id}.json").read_text())
    answer = json.loads((root / "answer" / "g3" / f"{case_id}.json").read_text())
    game_path = PROJECT / "benchmark" / "G3_kuhn_poker" / "game" / \
        f"{question['source_question_id']}.json"
    game = json.loads(game_path.read_text())
    _check_case(question, answer, game)
    return question, answer, game
