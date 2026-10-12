"""Rerun selected G3 turns at 16,392 thinking tokens and compare scoring rules."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig

from evaluate_first_pass import CONCLUSION, metrics
from rerun_g1_qwen3_models_16392 import BUDGET, MAX_TOKENS, capture
from run_qwen3_first_pass_all import MODELS, ROOT, jobs, save


TURNS = {"qwen3-8b": (6, 8, 9, 10),
         "qwen3-30b-a3b": (6, 7, 8, 9, 10)}
GAME = "g3"


def stage_path(model: str, job: dict):
    return (ROOT / "output" / GAME / model / ".rerun_16392_g3"
            / f"{job['case_id']}-T{job['turn']:02d}.json")


def selected_jobs(model: str) -> list[dict]:
    selected = []
    originals = {}
    for job in jobs():
        if job["game"] != GAME or job["turn"] not in TURNS[model]:
            continue
        case_id = job["case_id"]
        if case_id not in originals:
            originals[case_id] = json.loads(
                (ROOT / "output" / GAME / model / f"{case_id}.json").read_text(encoding="utf-8"))
        previous = originals[case_id]["turns"][job["turn"] - 1]
        for key in ("turn", "source_round", "prompt_sha256"):
            if previous[key] != job[key]:
                raise ValueError(f"First-pass mismatch: {model} {case_id} T{job['turn']}")
        job["sampling_seed"] = previous["sampling_seed"]
        selected.append(job)
    expected = 120 * len(TURNS[model])
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} selected jobs, found {len(selected)}")
    return selected


def run(model: str, shard_index: int, shard_count: int, batch_size: int) -> None:
    selected = [job for index, job in enumerate(selected_jobs(model))
                if index % shard_count == shard_index and not stage_path(model, job).exists()]
    print(f"{model} shard {shard_index}/{shard_count}: {len(selected)} pending", flush=True)
    if not selected:
        return
    llm = LLM(
        model=MODELS[model], tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=24576, max_num_seqs=batch_size,
        gpu_memory_utilization=0.95,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        seed=20261010,
        **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
    )
    for offset in range(0, len(selected), batch_size):
        batch = selected[offset:offset + batch_size]
        params = [SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
            seed=job["sampling_seed"], thinking_token_budget=BUDGET,
            max_tokens=MAX_TOKENS, skip_special_tokens=False,
        ) for job in batch]
        outputs = llm.chat(
            [[{"role": "user", "content": job["prompt"]}] for job in batch],
            sampling_params=params,
            chat_template_kwargs={"enable_thinking": True}, use_tqdm=False,
        )
        for job, output in zip(batch, outputs, strict=True):
            record = capture(job, output, batch_size)
            save(stage_path(model, job), record)
            print(f"{job['case_id']} T{job['turn']}: "
                  f"final={record['final_output']} truncated={record['truncated']}", flush=True)


def score_view(model: str, view: str, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        answer = json.loads((ROOT / "answer" / GAME / f"{case['case_id']}.json")
                            .read_text(encoding="utf-8"))
        for turn in case["turns"]:
            pred = turn["final_output"]
            tail = turn["raw_output"].split("</think>", 1)[0][-450:]
            conclusions = list(CONCLUSION.finditer(tail))
            rows.append({
                "case_id": case["case_id"],
                "source_question_id": case["source_question_id"],
                "turn": turn["turn"], "gold_level": answer["gold_level"],
                "accepted_levels": answer["accepted_levels"], "prediction": pred,
                "truncated": turn["truncated"],
                "possible_conclusion_conflict": bool(
                    conclusions and pred is not None and int(conclusions[-1].group(1)) != pred),
                "correct_accepted": pred in answer["accepted_levels"],
                "correct_exact": pred == answer["gold_level"],
            })
    if len(rows) != 1200:
        raise ValueError(f"Incomplete {view} view: {len(rows)}")
    by_round = defaultdict(list)
    by_level = defaultdict(list)
    for row in rows:
        by_round[row["turn"]].append(row)
        by_level[row["gold_level"]].append(row)
    return {
        "task": "1_predict", "game": GAME, "model": model,
        "status": "budget_16392_selected_turn_replacement" if view == "replacement"
                  else "budget_16392_oracle_best_of_two",
        "scoring": {
            "primary": "accuracy_accepted",
            "rule": ("Selected turns use their 16392-token rerun; other turns retain first-pass output."
                     if view == "replacement" else
                     "For selected turns, retain first-pass output if accepted-correct; otherwise use rerun if accepted-correct; otherwise retain first pass. Uses gold answers."),
            "accuracy_exact": "Prediction equals the program opponent's assigned level label.",
            "accuracy_accepted": "Prediction belongs to the case's equivalent-strategy accepted_levels.",
        },
        "coverage": {"expected_cases": 120, "completed_cases": 120,
                     "expected_predictions": 1200, "completed_predictions": 1200},
        "overall": metrics(rows),
        "rounds": [{"turn": turn, **metrics(group)} for turn, group in sorted(by_round.items())],
        "by_gold_level": [{"gold_level": level, **metrics(group)}
                          for level, group in sorted(by_level.items())],
        "invalid_turns": [f"{r['case_id']}:T{r['turn']}" for r in rows if r["prediction"] is None],
        "truncated_turns": [f"{r['case_id']}:T{r['turn']}" for r in rows if r["truncated"]],
        "possible_conclusion_conflicts": [f"{r['case_id']}:T{r['turn']}" for r in rows
                                          if r["possible_conclusion_conflict"]],
    }


def compare(model: str) -> None:
    selected = selected_jobs(model)
    missing = [job for job in selected if not stage_path(model, job).exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} rerun outputs for {model}")
    staged = {}
    for job in selected:
        new = json.loads(stage_path(model, job).read_text(encoding="utf-8"))
        for key in ("case_id", "turn", "source_round", "prompt_sha256", "sampling_seed"):
            if new[key] != job[key]:
                raise ValueError(f"Rerun mismatch: {model} {job['case_id']} T{job['turn']}")
        staged[(job["case_id"], job["turn"])] = new
    original_dir = ROOT / "output" / GAME / model
    view_dir = original_dir / ".rerun_16392_g3"
    views = {"replacement": [], "oracle_best_of_two": []}
    comparison_rows = []
    for path in sorted(original_dir.glob("*.json")):
        original = json.loads(path.read_text(encoding="utf-8"))
        answer = json.loads((ROOT / "answer" / GAME / path.name).read_text(encoding="utf-8"))
        replacement = dict(original)
        oracle = dict(original)
        for name, doc in (("replacement", replacement), ("oracle_best_of_two", oracle)):
            doc["inference_config"] = dict(original["inference_config"])
            doc["inference_config"]["selected_turn_rerun"] = {
                "turns": TURNS[model], "thinking_token_budget": BUDGET,
                "max_output_tokens": MAX_TOKENS, "same_prompt_and_sampling_seed": True,
                "selection_rule": name,
            }
            doc["turns"] = []
        for previous in original["turns"]:
            key = (path.stem, previous["turn"])
            new = staged.get(key)
            replacement["turns"].append(new if new is not None else previous)
            if new is None:
                oracle["turns"].append(previous)
                continue
            old_pred, new_pred = previous["final_output"], new["final_output"]
            old_correct = old_pred in answer["accepted_levels"]
            new_correct = new_pred in answer["accepted_levels"]
            choose_new = not old_correct and new_correct
            oracle["turns"].append(new if choose_new else previous)
            comparison_rows.append({
                "case_id": path.stem, "turn": previous["turn"],
                "gold_level": answer["gold_level"],
                "accepted_levels": answer["accepted_levels"],
                "old_prediction": old_pred, "new_prediction": new_pred,
                "old_correct_accepted": old_correct,
                "new_correct_accepted": new_correct,
                "oracle_selected": "rerun" if choose_new else "first_pass",
                "old_truncated": previous["truncated"], "new_truncated": new["truncated"],
                "old_invalid_final": old_pred is None, "new_invalid_final": new_pred is None,
                "new_reasoning_tokens": new["reasoning_tokens"],
            })
        save(view_dir / "replacement_view" / path.name, replacement)
        save(view_dir / "oracle_best_of_two_view" / path.name, oracle)
        views["replacement"].append(replacement)
        views["oracle_best_of_two"].append(oracle)
    if len(views["replacement"]) != 120 or len(comparison_rows) != len(selected):
        raise ValueError("Incomplete G3 views")
    results = {name: score_view(model, name, cases) for name, cases in views.items()}
    result_dir = ROOT / "result" / GAME
    save(result_dir / f"{model}-budget-16392.json", results["replacement"])
    save(result_dir / f"{model}-budget-16392-best-of-two.json", results["oracle_best_of_two"])
    by_round = defaultdict(list)
    for row in comparison_rows:
        by_round[row["turn"]].append(row)

    def counts(group):
        return {
            "selected": len(group),
            "old_correct_accepted": sum(r["old_correct_accepted"] for r in group),
            "new_correct_accepted": sum(r["new_correct_accepted"] for r in group),
            "oracle_correct_accepted": sum(r["old_correct_accepted"] or r["new_correct_accepted"] for r in group),
            "wrong_to_right": sum(not r["old_correct_accepted"] and r["new_correct_accepted"] for r in group),
            "right_to_wrong": sum(r["old_correct_accepted"] and not r["new_correct_accepted"] for r in group),
            "old_truncated": sum(r["old_truncated"] for r in group),
            "new_truncated": sum(r["new_truncated"] for r in group),
            "old_invalid_final": sum(r["old_invalid_final"] for r in group),
            "new_invalid_final": sum(r["new_invalid_final"] for r in group),
        }

    comparison = {
        "task": "1_predict", "game": GAME, "model": model,
        "old_thinking_token_budget": 8196, "new_thinking_token_budget": BUDGET,
        "selected_turns": TURNS[model], "same_prompt_and_sampling_seed": True,
        "original_outputs_preserved": True,
        "replacement_rule": "Use all selected high-budget outputs, including those that change from correct to incorrect.",
        "oracle_rule": "Choose an accepted-correct output when either attempt is accepted-correct; uses gold answers.",
        "overall_selected": counts(comparison_rows),
        "by_round": [{"turn": turn, **counts(group),
                      "replacement_round_correct": results["replacement"]["rounds"][turn - 1]["correct_accepted"],
                      "oracle_round_correct": results["oracle_best_of_two"]["rounds"][turn - 1]["correct_accepted"]}
                     for turn, group in sorted(by_round.items())],
        "rows": comparison_rows,
    }
    save(result_dir / f"{model}-budget-16392-comparison.json", comparison)
    print(json.dumps({"model": model, "selected": comparison["overall_selected"],
                      "replacement": results["replacement"]["overall"],
                      "oracle": results["oracle_best_of_two"]["overall"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(TURNS))
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare(args.model)
    elif args.shard_index is None or not 0 <= args.shard_index < args.shard_count:
        parser.error("Valid --shard-index required unless --compare is set")
    else:
        run(args.model, args.shard_index, args.shard_count, args.batch_size)


if __name__ == "__main__":
    main()
