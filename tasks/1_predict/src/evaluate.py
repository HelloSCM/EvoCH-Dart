"""Score completed Task 1 prediction outputs against their paired answers.

Example:
    python src/evaluate.py --game g1 --model qwen3-14b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def score(records: list[dict]) -> dict:
    count = len(records)
    accepted = sum(record["correct_accepted"] for record in records)
    exact = sum(record["correct_exact"] for record in records)
    return {
        "predictions": count,
        "correct_accepted": accepted,
        "accuracy_accepted": round(accepted / count, 6) if count else None,
        "correct_exact": exact,
        "accuracy_exact": round(exact / count, 6) if count else None,
    }


def grouped_scores(records: list[dict], key: str) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    result = []
    for value in sorted(groups):
        group = groups[value]
        row = {key: value, "completed_cases": len({r["case_id"] for r in group})}
        row.update(score(group))
        result.append(row)
    return result


def evaluate(game: str, model: str) -> tuple[Path, dict]:
    question_dir = ROOT / "question" / game
    answer_dir = ROOT / "answer" / game
    output_dir = ROOT / "output" / game / model
    question_paths = sorted(question_dir.glob("*.json"))
    if not question_paths:
        raise ValueError(f"No questions found in {question_dir}")

    expected_names = {path.name for path in question_paths}
    for directory in (answer_dir, output_dir):
        actual_names = {path.name for path in directory.glob("*.json")}
        if actual_names != expected_names:
            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)
            raise ValueError(f"Case mismatch in {directory}: missing={missing}, extra={extra}")

    cases = []
    records = []
    for question_path in question_paths:
        question = read_json(question_path)
        answer = read_json(answer_dir / question_path.name)
        output = read_json(output_dir / question_path.name)
        case_id = question_path.stem
        for document in (question, answer, output):
            if document["case_id"] != case_id:
                raise ValueError(f"Case ID mismatch: {question_path}")
        for field in ("task_id", "source_question_id"):
            if not (question[field] == answer[field] == output[field]):
                raise ValueError(f"{field} mismatch: {case_id}")
        if output["model"] != model:
            raise ValueError(f"Model mismatch: {case_id}")

        gold = answer["gold_level"]
        accepted = answer["accepted_levels"]
        if type(gold) is not int or gold not in range(6):
            raise ValueError(f"Invalid gold level: {case_id}")
        if not accepted or any(type(level) is not int or level not in range(6) for level in accepted):
            raise ValueError(f"Invalid accepted levels: {case_id}")
        if len(set(accepted)) != len(accepted) or gold not in accepted:
            raise ValueError(f"Inconsistent accepted levels: {case_id}")
        question_turns = question["turns"]
        output_turns = output["turns"]
        if len(question_turns) != answer["turn_count"] or len(output_turns) != len(question_turns):
            raise ValueError(f"Turn count mismatch: {case_id}")

        case_records = []
        for question_turn, output_turn in zip(question_turns, output_turns, strict=True):
            turn = question_turn["turn"]
            if turn != len(case_records) + 1:
                raise ValueError(f"Nonconsecutive turns: {case_id}")
            if (turn, question_turn["source_round"]) != (
                output_turn["turn"], output_turn["source_round"]
            ):
                raise ValueError(f"Turn alignment mismatch: {case_id}, turn {turn}")
            prompt_hash = hashlib.sha256(question_turn["prompt"].encode("utf-8")).hexdigest()
            if output_turn["prompt_sha256"] != prompt_hash:
                raise ValueError(f"Prompt mismatch: {case_id}, turn {turn}")
            prediction = output_turn["final_output"]
            if type(prediction) is not int or prediction not in range(6):
                raise ValueError(f"Invalid prediction: {case_id}, turn {turn}")
            raw_answer = output_turn["raw_output"].rsplit("</think>", 1)[-1].strip()
            if raw_answer != str(prediction):
                raise ValueError(f"Raw answer mismatch: {case_id}, turn {turn}")

            record = {
                "case_id": case_id,
                "source_question_id": question["source_question_id"],
                "gold_level": gold,
                "turn": turn,
                "prediction": prediction,
                "correct_accepted": prediction in accepted,
                "correct_exact": prediction == gold,
            }
            case_records.append(record)
            records.append(record)
        cases.append(
            {
                "case_id": case_id,
                "source_question_id": question["source_question_id"],
                "gold_level": gold,
                "accepted_levels": accepted,
                "completed_turns": len(case_records),
                "score": score(case_records),
                "turns": [
                    {
                        "turn": record["turn"],
                        "prediction": record["prediction"],
                        "correct_accepted": record["correct_accepted"],
                        "correct_exact": record["correct_exact"],
                    }
                    for record in case_records
                ],
            }
        )

    rounds = grouped_scores(records, "turn")
    levels = grouped_scores(records, "gold_level")
    for level in levels:
        subset = [record for record in records if record["gold_level"] == level["gold_level"]]
        level["rounds"] = grouped_scores(subset, "turn")
    result = {
        "task": "1_predict",
        "game": game,
        "model": model,
        "scoring": {
            "primary": "accuracy_accepted",
            "accuracy_accepted": "prediction is in the case's accepted_levels",
            "accuracy_exact": "prediction equals the case's gold_level",
            "rounds": "Each turn is an independent prediction using observations through that turn.",
        },
        "coverage": {
            "expected_cases": len(question_paths),
            "completed_cases": len(cases),
            "expected_predictions": sum(len(read_json(path)["turns"]) for path in question_paths),
            "completed_predictions": len(records),
            "source_questions": len({case["source_question_id"] for case in cases}),
        },
        "overall": score(records),
        "rounds": rounds,
        "by_gold_level": levels,
        "by_source_question": grouped_scores(records, "source_question_id"),
        "cases": cases,
    }
    destination = ROOT / "result" / game / f"{model}.json"
    return destination, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, choices=[f"g{i}" for i in range(1, 9)])
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    destination, result = evaluate(args.game, args.model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary_path = Path(stream.name)
    os.replace(temporary_path, destination)
    print(destination)
    print(json.dumps({"coverage": result["coverage"], "overall": result["overall"], "rounds": result["rounds"]}, indent=2))


if __name__ == "__main__":
    main()
