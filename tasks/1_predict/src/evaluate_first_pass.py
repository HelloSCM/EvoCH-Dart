"""Score a complete first pass while retaining truncated and invalid outputs.

Unlike evaluate.py, this report counts an invalid final answer as incorrect and
keeps a separate non-truncated accuracy. It never replaces the formal result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONCLUSION = re.compile(
    r"(?i)(?:final answer is|the answer is|answer is|"
    r"(?:fixed |correct )?(?:cognitive )?level is|"
    r"conclude (?:that )?(?:it is )?level|"
    r"(?:I(?:'ll| will)\s+)?(?:go with|settle on|choose)\s+(?:level\s*)?)"
    r"\s*(?:level\s*)?([0-5])\b"
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(rows: list[dict]) -> dict:
    total = len(rows)
    valid = [row for row in rows if row["prediction"] is not None]
    clean = [row for row in rows if not row["truncated"]]
    return {
        "predictions": total,
        "valid_final": len(valid),
        "truncated": sum(row["truncated"] for row in rows),
        "possible_conclusion_conflicts": sum(row["possible_conclusion_conflict"] for row in rows),
        "correct_accepted": sum(row["correct_accepted"] for row in rows),
        "accuracy_accepted": round(sum(row["correct_accepted"] for row in rows) / total, 6),
        "correct_exact": sum(row["correct_exact"] for row in rows),
        "accuracy_exact": round(sum(row["correct_exact"] for row in rows) / total, 6),
        "nontruncated_predictions": len(clean),
        "nontruncated_correct_accepted": sum(row["correct_accepted"] for row in clean),
        "nontruncated_accuracy_accepted": (
            round(sum(row["correct_accepted"] for row in clean) / len(clean), 6)
            if clean else None
        ),
        "nontruncated_correct_exact": sum(row["correct_exact"] for row in clean),
        "nontruncated_accuracy_exact": (
            round(sum(row["correct_exact"] for row in clean) / len(clean), 6)
            if clean else None
        ),
    }


def evaluate(game: str, model: str) -> tuple[Path, dict]:
    questions = ROOT / "question" / game
    answers = ROOT / "answer" / game
    outputs = ROOT / "output" / game / model
    paths = sorted(questions.glob("*.json"))
    expected = {path.name for path in paths}
    if not expected or {path.name for path in answers.glob("*.json")} != expected:
        raise ValueError("Question/answer cases do not align")
    if {path.name for path in outputs.glob("*.json")} != expected:
        raise ValueError("Question/output cases do not align")
    rows = []
    for path in paths:
        question, answer, output = read(path), read(answers / path.name), read(outputs / path.name)
        for doc in (question, answer, output):
            if doc["case_id"] != path.stem or doc["source_question_id"] != question["source_question_id"]:
                raise ValueError(f"Case mismatch: {path.name}")
        if output["model"] != model or len(question["turns"]) != len(output["turns"]):
            raise ValueError(f"Model or turn mismatch: {path.name}")
        for qturn, oturn in zip(question["turns"], output["turns"], strict=True):
            turn = qturn["turn"]
            if (oturn["turn"] != turn or oturn["source_round"] != qturn["source_round"]
                    or oturn["prompt_sha256"] != hashlib.sha256(qturn["prompt"].encode()).hexdigest()):
                raise ValueError(f"Prompt mismatch: {path.name} T{turn}")
            prediction = oturn["final_output"]
            if prediction is not None and (type(prediction) is not int or prediction not in range(6)):
                raise ValueError(f"Invalid stored prediction: {path.name} T{turn}")
            raw_final = oturn["raw_output"].rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
            if prediction is not None and raw_final != str(prediction):
                raise ValueError(f"Raw final mismatch: {path.name} T{turn}")
            thought_tail = oturn["raw_output"].split("</think>", 1)[0][-450:]
            conclusions = list(CONCLUSION.finditer(thought_tail))
            possible_conflict = bool(conclusions and prediction is not None
                                     and int(conclusions[-1].group(1)) != prediction)
            rows.append({
                "case_id": path.stem,
                "source_question_id": question["source_question_id"],
                "turn": turn,
                "gold_level": answer["gold_level"],
                "accepted_levels": answer["accepted_levels"],
                "prediction": prediction,
                "truncated": oturn["truncated"],
                "possible_conclusion_conflict": possible_conflict,
                "correct_accepted": prediction in answer["accepted_levels"],
                "correct_exact": prediction == answer["gold_level"],
            })
    by_round = defaultdict(list)
    by_level = defaultdict(list)
    for row in rows:
        by_round[row["turn"]].append(row)
        by_level[row["gold_level"]].append(row)
    result = {
        "task": "1_predict", "game": game, "model": model,
        "status": "first_pass_provisional",
        "scoring": {
            "primary": "accuracy_exact" if game in {"g4", "g5", "g6", "g7"} else "accuracy_accepted",
            "rule": "Invalid final answers count as incorrect; numeric answers from truncated reasoning are included and separately flagged.",
            "accuracy_exact": "Prediction equals the program opponent's assigned level label.",
            "accuracy_accepted": "Prediction belongs to the case's equivalent-strategy accepted_levels.",
        },
        "coverage": {"expected_cases": len(paths), "completed_cases": len(paths),
                     "expected_predictions": sum(len(read(path)["turns"]) for path in paths),
                     "completed_predictions": len(rows)},
        "overall": metrics(rows),
        "rounds": [{"turn": turn, **metrics(group)} for turn, group in sorted(by_round.items())],
        "by_gold_level": [{"gold_level": level, **metrics(group)} for level, group in sorted(by_level.items())],
        "invalid_turns": [f"{row['case_id']}:T{row['turn']}" for row in rows if row["prediction"] is None],
        "truncated_turns": [f"{row['case_id']}:T{row['turn']}" for row in rows if row["truncated"]],
        "possible_conclusion_conflicts": [f"{row['case_id']}:T{row['turn']}" for row in rows
                                          if row["possible_conclusion_conflict"]],
    }
    return ROOT / "result" / game / f"{model}-first-pass.json", result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    destination, result = evaluate(args.game, args.model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(destination)
    print(json.dumps({"coverage": result["coverage"], "overall": result["overall"],
                      "rounds": result["rounds"], "invalid_turns": result["invalid_turns"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
