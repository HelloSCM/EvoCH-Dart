"""Build compact first-pass review tables for the four new Qwen3 models."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-30b-a3b")
GAMES = tuple(f"g{i}" for i in range(1, 9))
DEST = ROOT / "result" / "_qwen3_first_pass"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    game_rows = []
    round_rows = []
    for model in MODELS:
        for game in GAMES:
            result = read(ROOT / "result" / game / f"{model}-first-pass.json")
            issues = read(ROOT / "result" / game / f"{model}-problem-samples.json")
            primary = result["scoring"]["primary"]
            overall = result["overall"]
            issue_counts = issues["counts"]
            game_rows.append({
                "model": model,
                "game": game.upper(),
                "primary_metric": primary,
                "predictions": overall["predictions"],
                "correct_primary": overall["correct_" + primary.removeprefix("accuracy_")],
                "accuracy_primary_pct": round(overall[primary] * 100, 4),
                "correct_exact": overall["correct_exact"],
                "accuracy_exact_pct": round(overall["accuracy_exact"] * 100, 4),
                "correct_accepted": overall["correct_accepted"],
                "accuracy_accepted_pct": round(overall["accuracy_accepted"] * 100, 4),
                "truncated": issue_counts["truncated"],
                "invalid_final": issue_counts["invalid_final"],
                "possible_conclusion_conflict": issue_counts["possible_conclusion_conflict"],
                "problem_rows": issue_counts["rows"],
            })
            for round_result in result["rounds"]:
                round_rows.append({
                    "model": model,
                    "game": game.upper(),
                    "turn": round_result["turn"],
                    "primary_metric": primary,
                    "predictions": round_result["predictions"],
                    "correct_primary": round_result["correct_" + primary.removeprefix("accuracy_")],
                    "accuracy_primary_pct": round(round_result[primary] * 100, 4),
                    "truncated": round_result["truncated"],
                    "invalid_final": round_result["predictions"] - round_result["valid_final"],
                })
    if len(game_rows) != 32 or len(round_rows) != 320:
        raise ValueError("Incomplete four-model summary")
    save_csv(DEST / "by_game.csv", (
        "model", "game", "primary_metric", "predictions", "correct_primary",
        "accuracy_primary_pct", "correct_exact", "accuracy_exact_pct",
        "correct_accepted", "accuracy_accepted_pct", "truncated",
        "invalid_final", "possible_conclusion_conflict", "problem_rows",
    ), game_rows)
    save_csv(DEST / "by_game_round.csv", (
        "model", "game", "turn", "primary_metric", "predictions",
        "correct_primary", "accuracy_primary_pct", "truncated", "invalid_final",
    ), round_rows)
    print(DEST / "by_game.csv")
    print(DEST / "by_game_round.csv")


if __name__ == "__main__":
    main()
