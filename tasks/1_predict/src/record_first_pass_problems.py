"""Record first-pass technical issues and incorrect predictions for rerun review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GAMES = tuple(f"g{i}" for i in range(1, 9))


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def record_game(game: str, model: str) -> dict:
    score = read(ROOT / "result" / game / f"{model}-first-pass.json")
    metric = score["scoring"]["primary"]
    if metric not in ("accuracy_exact", "accuracy_accepted"):
        raise ValueError(f"Unexpected primary metric for {game}/{model}")
    invalid = set(score["invalid_turns"])
    truncated = set(score["truncated_turns"])
    conflicts = set(score["possible_conclusion_conflicts"])
    rows = []
    expected_cases = score["coverage"]["expected_cases"]
    outputs = sorted((ROOT / "output" / game / model).glob("*.json"))
    if len(outputs) != expected_cases:
        raise ValueError(f"Output case count mismatch for {game}/{model}")
    for path in outputs:
        output = read(path)
        answer = read(ROOT / "answer" / game / path.name)
        question = read(ROOT / "question" / game / path.name)
        if (output["case_id"] != answer["case_id"]
                or output["case_id"] != question["case_id"]
                or len(output["turns"]) != 10):
            raise ValueError(f"Case mismatch: {path}")
        for item in output["turns"]:
            turn = item["turn"]
            key = f"{path.stem}:T{turn}"
            prediction = item["final_output"]
            correct_exact = prediction == answer["gold_level"]
            correct_accepted = prediction in answer["accepted_levels"]
            correct_primary = correct_exact if metric == "accuracy_exact" else correct_accepted
            is_invalid = prediction is None
            is_truncated = item["truncated"]
            conflict = key in conflicts
            if is_invalid != (key in invalid) or is_truncated != (key in truncated):
                raise ValueError(f"Issue flag mismatch: {game}/{model} {key}")
            technical_issue = is_invalid or is_truncated or conflict
            if not technical_issue and correct_primary:
                continue
            rows.append({
                "case_id": path.stem,
                "source_question_id": question["source_question_id"],
                "turn": turn,
                "source_round": item["source_round"],
                "gold_level": answer["gold_level"],
                "accepted_levels": answer["accepted_levels"],
                "prediction": prediction,
                "primary_metric": metric,
                "correct_primary": correct_primary,
                "correct_exact": correct_exact,
                "correct_accepted": correct_accepted,
                "technical_issue": technical_issue,
                "truncated": is_truncated,
                "invalid_final": is_invalid,
                "possible_conclusion_conflict": conflict,
                "thinking_token_budget": item["thinking_token_budget"],
                "reasoning_tokens": item["reasoning_tokens"],
                "finish_reason": item["finish_reason"],
                "prompt_sha256": item["prompt_sha256"],
            })
    expected_turns = score["coverage"]["completed_predictions"]
    incorrect = expected_turns - score["overall"]["correct_exact" if metric == "accuracy_exact"
                                                   else "correct_accepted"]
    if sum(not row["correct_primary"] for row in rows) != incorrect:
        raise ValueError(f"Incorrect count mismatch for {game}/{model}")
    if sum(row["truncated"] for row in rows) != score["overall"]["truncated"]:
        raise ValueError(f"Truncation count mismatch for {game}/{model}")
    return {
        "task": "1_predict",
        "game": game,
        "model": model,
        "status": "first_pass_provisional",
        "primary_metric": metric,
        "rule": "Rows include every incorrect primary prediction or any technical issue; flags may overlap.",
        "issue_note": "Possible conclusion conflicts are heuristic flags and have not been manually adjudicated.",
        "counts": {
            "predictions": expected_turns,
            "rows": len(rows),
            "incorrect_primary": incorrect,
            "technical_issue": sum(row["technical_issue"] for row in rows),
            "truncated": sum(row["truncated"] for row in rows),
            "invalid_final": sum(row["invalid_final"] for row in rows),
            "possible_conclusion_conflict": sum(row["possible_conclusion_conflict"] for row in rows),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    totals = {"predictions": 0, "rows": 0, "incorrect_primary": 0,
              "technical_issue": 0, "truncated": 0, "invalid_final": 0,
              "possible_conclusion_conflict": 0}
    for game in GAMES:
        report = record_game(game, args.model)
        destination = ROOT / "result" / game / f"{args.model}-problem-samples.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(game, report["counts"], destination)
        for key in totals:
            totals[key] += report["counts"][key]
    print("all", totals)


if __name__ == "__main__":
    main()
