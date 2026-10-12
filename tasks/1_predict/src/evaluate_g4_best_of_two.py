"""Record one selected G4 prediction per turn using strict best-of-two selection.

Only first-pass turns 8–10 that reached the 8196-token thinking budget have a
second, 16392-token attempt. Both attempts remain in their original locations.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / "question" / "g4"
ANSWER = ROOT / "answer" / "g4"
OUTPUT = ROOT / "output" / "g4" / "qwen3-14b"
RERUN = OUTPUT / ".rerun_16392_8_10"
DESTINATION = ROOT / "result" / "g4" / "qwen3-14b.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_attempt(record: dict, question_turn: dict, case_id: str) -> None:
    expected_hash = hashlib.sha256(question_turn["prompt"].encode("utf-8")).hexdigest()
    if (record["turn"] != question_turn["turn"]
            or record["source_round"] != question_turn["source_round"]
            or record["prompt_sha256"] != expected_hash):
        raise ValueError(f"Prompt mismatch: {case_id} T{question_turn['turn']}")
    prediction = record["final_output"]
    if prediction is not None and (type(prediction) is not int or prediction not in range(6)):
        raise ValueError(f"Invalid prediction value: {case_id} T{question_turn['turn']}")
    if prediction is not None:
        final_text = record["raw_output"].rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
        if final_text != str(prediction):
            raise ValueError(f"Final text mismatch: {case_id} T{question_turn['turn']}")


def metrics(rows: list[dict]) -> dict:
    count = len(rows)
    return {
        "predictions": count,
        "correct_accepted": sum(row["correct_accepted"] for row in rows),
        "accuracy_accepted": round(sum(row["correct_accepted"] for row in rows) / count, 6),
        "correct_exact": sum(row["correct_exact"] for row in rows),
        "accuracy_exact": round(sum(row["correct_exact"] for row in rows) / count, 6),
        "rerun_prompts": sum(row["rerun_available"] for row in rows),
        "selected_from_rerun": sum(row["selected_attempt"] == "rerun_16392" for row in rows),
        "first_pass_truncated": sum(row["first_pass_truncated"] for row in rows),
    }


def grouped(rows: list[dict], key: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return [{key: value, "completed_cases": len({row["case_id"] for row in group}),
             **metrics(group)} for value, group in sorted(groups.items())]


def build() -> dict:
    paths = sorted(QUESTION.glob("*.json"))
    expected = {path.name for path in paths}
    if len(paths) != 60 or {path.name for path in ANSWER.glob("*.json")} != expected:
        raise ValueError("Expected 60 aligned G4 question/answer cases")
    if {path.name for path in OUTPUT.glob("*.json")} != expected:
        raise ValueError("G4 first-pass output cases do not align")

    rows = []
    cases = []
    expected_reruns = set()
    for path in paths:
        question, answer, output = read(path), read(ANSWER / path.name), read(OUTPUT / path.name)
        case_id = path.stem
        for doc in (question, answer, output):
            if doc["case_id"] != case_id or doc["source_question_id"] != question["source_question_id"]:
                raise ValueError(f"Case metadata mismatch: {case_id}")
        if output["model"] != "qwen3-14b" or len(question["turns"]) != 10 or len(output["turns"]) != 10:
            raise ValueError(f"Unexpected model or turn count: {case_id}")
        if answer["gold_level"] not in answer["accepted_levels"]:
            raise ValueError(f"Inconsistent gold/accepted levels: {case_id}")
        case_rows = []
        for qturn, first in zip(question["turns"], output["turns"], strict=True):
            validate_attempt(first, qturn, case_id)
            turn = qturn["turn"]
            rerun_path = RERUN / f"{case_id}-T{turn:02d}.json"
            should_rerun = turn in (8, 9, 10) and first["truncated"]
            if should_rerun:
                expected_reruns.add(rerun_path.name)
                if not rerun_path.exists():
                    raise ValueError(f"Missing expected rerun: {case_id} T{turn}")
                second = read(rerun_path)
                validate_attempt(second, qturn, case_id)
                if second["case_id"] != case_id or second["sampling_seed"] != first["sampling_seed"]:
                    raise ValueError(f"Rerun seed or case mismatch: {case_id} T{turn}")
            else:
                if rerun_path.exists():
                    raise ValueError(f"Unexpected rerun: {case_id} T{turn}")
                second = None
            first_prediction = first["final_output"]
            second_prediction = second["final_output"] if second is not None else None
            first_correct = first_prediction == answer["gold_level"]
            second_correct = second is not None and second_prediction == answer["gold_level"]
            if first_correct or (not second_correct and first_prediction is not None):
                prediction = first_prediction
                selected_attempt = "first_pass_8196"
            elif second is not None:
                prediction = second_prediction
                selected_attempt = "rerun_16392"
            else:
                prediction = first_prediction
                selected_attempt = "first_pass_8196"
            row = {
                "case_id": case_id,
                "source_question_id": question["source_question_id"],
                "gold_level": answer["gold_level"],
                "turn": turn,
                "source_round": qturn["source_round"],
                "prediction": prediction,
                "selected_attempt": selected_attempt,
                "rerun_available": second is not None,
                "first_pass_truncated": first["truncated"],
                "correct_accepted": prediction in answer["accepted_levels"],
                "correct_exact": prediction == answer["gold_level"],
            }
            rows.append(row)
            case_rows.append({key: row[key] for key in (
                "turn", "source_round", "prediction", "selected_attempt",
                "rerun_available", "first_pass_truncated", "correct_accepted", "correct_exact")})
        cases.append({
            "case_id": case_id,
            "source_question_id": question["source_question_id"],
            "gold_level": answer["gold_level"],
            "accepted_levels": answer["accepted_levels"],
            "score": metrics(rows[-len(case_rows):]),
            "turns": case_rows,
        })
    actual_reruns = {path.name for path in RERUN.glob("G4-*.json")}
    if actual_reruns != expected_reruns or len(expected_reruns) != 24:
        raise ValueError("Rerun set does not match the 24 selected truncated turns")
    if len(rows) != 600:
        raise ValueError(f"Expected 600 predictions, found {len(rows)}")
    return {
        "task": "1_predict", "game": "g4", "model": "qwen3-14b",
        "scoring": {
            "primary": "accuracy_exact",
            "rule": "If either attempt matches gold_level, retain a matching attempt; if both match, retain the first. If neither matches, retain the first valid final answer.",
            "rerun_selection": "Only first-pass turns 8–10 marked truncated were rerun at 16392 thinking tokens.",
            "remark": "Correct-attempt selection uses gold_level. This is an oracle best-of-two metric, not a deployable rule for choosing among multiple rolls without feedback.",
            "accuracy_accepted": "Secondary equivalent-strategy accuracy on the selected single prediction.",
            "raw_attempts": "First-pass and rerun raw outputs remain separate under output/g4/qwen3-14b/.",
        },
        "coverage": {"expected_cases": 60, "completed_cases": len(cases),
                     "expected_predictions": 600, "completed_predictions": len(rows),
                     "rerun_predictions": len(expected_reruns)},
        "overall": metrics(rows),
        "rounds": grouped(rows, "turn"),
        "by_gold_level": grouped(rows, "gold_level"),
        "by_source_question": grouped(rows, "source_question_id"),
        "cases": cases,
    }


def main() -> None:
    result = build()
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=DESTINATION.parent, delete=False) as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, DESTINATION)
    print(DESTINATION)
    print(json.dumps({"coverage": result["coverage"], "overall": result["overall"],
                      "rounds": result["rounds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
