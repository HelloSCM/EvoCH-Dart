"""Regenerate Task 1 prediction JSONs and accuracy CSVs per model."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "summary"
GAMES = tuple(f"g{i}" for i in range(1, 9))
MODELS = ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-30b-a3b")
CASE_COUNTS = {"g1": 60, "g2": 6, "g3": 120, "g4": 60,
               "g5": 60, "g6": 60, "g7": 6, "g8": 6}
PRIMARY = {g: ("accepted" if g in {"g1", "g2", "g3", "g8"} else "exact") for g in GAMES}
RERUN = {
    "qwen3-4b": {"g1": "budget-16392", "g7": "budget-16392", "g8": "budget-16392"},
    "qwen3-8b": {
        "g1": "budget-16392", "g3": "budget-16392-best-of-two",
        "g5": "budget-16392-best-of-two", "g6": "budget-16392-best-of-two",
        "g7": "budget-16392", "g8": "budget-16392",
    },
    "qwen3-30b-a3b": {
        "g1": "budget-16392", "g3": "budget-16392-best-of-two",
        "g4": "budget-16392-best-of-two", "g5": "budget-16392-best-of-two",
        "g6": "budget-16392-best-of-two", "g7": "budget-16392",
        "g8": "budget-16392",
    },
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sources(model: str, game: str) -> tuple[Path, Path]:
    suffix = RERUN.get(model, {}).get(game)
    base = ROOT / "output" / game / model
    if suffix:
        score = ROOT / "result" / game / f"{model}-{suffix}.json"
        view = "oracle_best_of_two_view" if suffix.endswith("best-of-two") else "replacement_view"
        return score, base / f".rerun_16392_{game}" / view
    if model == "qwen3-14b" and game != "g8":
        return ROOT / "result" / game / f"{model}.json", base
    return ROOT / "result" / game / f"{model}-first-pass.json", base


def check_score(model: str, game: str, score: dict) -> None:
    if (score["model"] != model or score["game"] != game
            or score["scoring"]["primary"] != f"accuracy_{PRIMARY[game]}"
            or score["coverage"]["completed_cases"] != CASE_COUNTS[game]
            or score["overall"]["predictions"] != CASE_COUNTS[game] * 10
            or len(score["rounds"]) != 10):
        raise ValueError(f"Incomplete or unexpected score for {model} {game}")


def model_predictions(model: str) -> tuple[dict, dict]:
    slug = model.replace("-", "_").replace(".", "_")
    prediction_dir = SUMMARY / "prediction" / slug
    by_round: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_level_round: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    total_cases = 0
    for game in GAMES:
        score_path, output_dir = sources(model, game)
        score = read(score_path)
        check_score(model, game, score)
        cases = {case["case_id"]: case for case in score.get("cases", [])}
        qdir = ROOT / "question" / game
        adir = ROOT / "answer" / game
        questions = sorted(qdir.glob("*.json"))
        names = {path.name for path in questions}
        if (len(questions) != CASE_COUNTS[game]
                or {path.name for path in adir.glob("*.json")} != names
                or {path.name for path in output_dir.glob("*.json")} != names):
            raise ValueError(f"Question/answer/output coverage mismatch: {model} {game}")
        if cases and set(cases) != {path.stem for path in questions}:
            raise ValueError(f"Scored cases mismatch: {model} {game}")
        for qpath in questions:
            q = read(qpath)
            a = read(adir / qpath.name)
            o = read(output_dir / qpath.name)
            case_id = qpath.stem
            if (any(doc["case_id"] != case_id for doc in (q, a, o))
                    or a["source_question_id"] != q["source_question_id"]
                    or o["source_question_id"] != q["source_question_id"]
                    or o["model"] != model
                    or len(q["turns"]) != 10 or len(o["turns"]) != 10):
                raise ValueError(f"Case metadata mismatch: {model} {case_id}")
            scored_case = cases.get(case_id)
            if scored_case and (scored_case["gold_level"] != a["gold_level"]
                                or scored_case["accepted_levels"] != a["accepted_levels"]):
                raise ValueError(f"Scored answer mismatch: {model} {case_id}")
            turns = []
            for index, (qt, ot) in enumerate(zip(q["turns"], o["turns"], strict=True)):
                turn = index + 1
                prompt_hash = hashlib.sha256(qt["prompt"].encode("utf-8")).hexdigest()
                if (qt["turn"] != turn or ot["turn"] != turn
                        or qt["source_round"] != ot["source_round"]
                        or ot["prompt_sha256"] != prompt_hash):
                    raise ValueError(f"Prompt mismatch: {model} {case_id} T{turn}")
                selected = scored_case["turns"][index] if scored_case else None
                if selected and selected["turn"] != turn:
                    raise ValueError(f"Scored turn mismatch: {model} {case_id} T{turn}")
                prediction = selected["prediction"] if selected else ot["final_output"]
                if prediction is not None and (type(prediction) is not int or prediction not in range(6)):
                    raise ValueError(f"Invalid prediction: {model} {case_id} T{turn}")
                exact = prediction == a["gold_level"]
                accepted = prediction in a["accepted_levels"]
                if selected and (selected["correct_exact"] != exact
                                 or selected["correct_accepted"] != accepted):
                    raise ValueError(f"Scored correctness mismatch: {model} {case_id} T{turn}")
                primary_correct = int(accepted if PRIMARY[game] == "accepted" else exact)
                by_round[(game, turn)].append(primary_correct)
                by_level_round[(game, a["gold_level"], turn)].append(primary_correct)
                turns.append({"turn": turn, "source_round": qt["source_round"],
                              "predicted_level": prediction})
            write_json(prediction_dir / game / qpath.name, {
                "case_id": case_id,
                "task_id": q["task_id"],
                "source_question_id": q["source_question_id"],
                "model": model,
                "turn_count": 10,
                "source_result": str(score_path.relative_to(ROOT)),
                "predictions": turns,
            })
            total_cases += 1
        correct = sum(sum(by_round[(game, t)]) for t in range(1, 11))
        if correct != score["overall"][f"correct_{PRIMARY[game]}"]:
            raise ValueError(f"Overall mismatch: {model} {game}")
        for item in score["rounds"]:
            group = by_round[(game, item["turn"])]
            if (len(group) != CASE_COUNTS[game]
                    or sum(group) != item[f"correct_{PRIMARY[game]}"]):
                raise ValueError(f"Round mismatch: {model} {game} T{item['turn']}")
    if total_cases != 378 or sum(map(len, by_round.values())) != 3780:
        raise ValueError(f"Incomplete prediction summary: {model}")
    return by_round, by_level_round


def pct(values: list[int]) -> float:
    if not values:
        raise ValueError("Missing accuracy denominator")
    return 100 * sum(values) / len(values)


def model_accuracy(model: str, by_round: dict, by_level_round: dict) -> tuple[list[dict], list[dict]]:
    slug = model.replace("-", "_").replace(".", "_")
    dest = SUMMARY / "accuracy" / slug
    dest.mkdir(parents=True, exist_ok=True)
    for old_csv in dest.glob("*.csv"):
        old_csv.unlink()
    columns = tuple(game.upper() for game in GAMES)

    rounds = []
    for turn in range(1, 11):
        row = {"turn": turn}
        for game in GAMES:
            row[game.upper()] = round(pct(by_round[(game, turn)]), 6)
        row["all_games"] = round(sum(row[name] for name in columns) / 8, 6)
        rounds.append(row)
    overall = {"turn": "overall_10_rounds"}
    for game in GAMES:
        values = [value for turn in range(1, 11) for value in by_round[(game, turn)]]
        overall[game.upper()] = round(pct(values), 6)
    overall["all_games"] = round(sum(overall[name] for name in columns) / 8, 6)
    rounds.append(overall)

    levels = []
    for level in range(6):
        row = {"gold_level": level}
        for game in GAMES:
            row[game.upper()] = round(max(
                pct(by_level_round[(game, level, turn)]) for turn in range(1, 11)), 6)
        row["all_games"] = round(sum(row[name] for name in columns) / 8, 6)
        levels.append(row)
    level_overall = {"gold_level": "overall_6_levels"}
    for game in GAMES:
        level_overall[game.upper()] = round(sum(row[game.upper()] for row in levels) / 6, 6)
    level_overall["all_games"] = round(
        sum(level_overall[name] for name in columns) / 8, 6)
    levels.append(level_overall)

    write_csv(dest / "accuracy_by_round.csv", ("turn",) + columns + ("all_games",), rounds)
    write_csv(dest / "max_accuracy_by_level.csv", ("gold_level",) + columns + ("all_games",), levels)
    if len(list(dest.glob("*.csv"))) != 2:
        raise ValueError(f"Expected exactly two CSVs for {model}")
    print(f"{model}: 378 prediction JSONs, 2 accuracy CSVs")
    return rounds, levels


def main() -> None:
    combined_rounds: list[dict] = []
    combined_levels: list[dict] = []
    for model in MODELS:
        slug = model.replace("-", "_").replace(".", "_")
        old_csv = SUMMARY / "prediction" / slug / "predictions.csv"
        if old_csv.exists():
            old_csv.unlink()
        by_round, by_level_round = model_predictions(model)
        rounds, levels = model_accuracy(model, by_round, by_level_round)
        if not combined_rounds:
            combined_rounds = [{"turn": row["turn"]} for row in rounds]
            combined_levels = [{"gold_level": row["gold_level"]} for row in levels]
        for combined, row in zip(combined_rounds, rounds, strict=True):
            if combined["turn"] != row["turn"]:
                raise ValueError("Round summary mismatch across models")
            combined[slug] = row["all_games"]
        for combined, row in zip(combined_levels, levels, strict=True):
            if combined["gold_level"] != row["gold_level"]:
                raise ValueError("Level summary mismatch across models")
            combined[slug] = row["all_games"]
    model_columns = tuple(model.replace("-", "_").replace(".", "_") for model in MODELS)
    accuracy_root = SUMMARY / "accuracy"
    write_csv(accuracy_root / "all_models_accuracy_by_round.csv",
              ("turn",) + model_columns, combined_rounds)
    write_csv(accuracy_root / "all_models_max_accuracy_by_level.csv",
              ("gold_level",) + model_columns, combined_levels)


if __name__ == "__main__":
    main()
