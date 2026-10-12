"""Rerun selected G1 turns once with 16,392 thinking tokens on ten GPUs.

The original case files remain untouched. The high-budget turns and a complete
replacement-view case file are saved separately for later review.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig

from evaluate_first_pass import CONCLUSION, metrics
from run_qwen3_first_pass_all import MODELS, ROOT, digest, jobs, save


TURNS = {"qwen3-4b": (8, 9, 10), "qwen3-8b": (4, 5, 6, 7, 8, 9, 10),
         "qwen3-30b-a3b": (5, 6, 7, 8, 9, 10)}
BUDGET = 16392
MAX_TOKENS = BUDGET + 64
THINK_START_ID = 151667
THINK_END_ID = 151668


def stage_path(model: str, job: dict) -> Path:
    return (ROOT / "output" / "g1" / model / ".rerun_16392_g1"
            / f"{job['case_id']}-T{job['turn']:02d}.json")


def selected_jobs(model: str) -> list[dict]:
    selected = []
    originals = {}
    for job in jobs():
        if job["game"] != "g1" or job["turn"] not in TURNS[model]:
            continue
        case_id = job["case_id"]
        if case_id not in originals:
            originals[case_id] = json.loads(
                (ROOT / "output" / "g1" / model / f"{case_id}.json").read_text(encoding="utf-8"))
        previous = originals[case_id]["turns"][job["turn"] - 1]
        for key in ("turn", "source_round", "prompt_sha256"):
            if previous[key] != job[key]:
                raise ValueError(f"First-pass mismatch: {model} {case_id} T{job['turn']}")
        job["sampling_seed"] = previous["sampling_seed"]
        selected.append(job)
    expected = 60 * len(TURNS[model])
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} selected jobs, found {len(selected)}")
    return selected


def capture(job: dict, output, batch_size: int) -> dict:
    sample = output.outputs[0]
    raw = sample.text
    final_text = raw.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
    final_output = int(final_text) if re.fullmatch(r"[0-5]", final_text) else None
    token_ids = sample.token_ids
    reasoning_tokens = None
    if THINK_START_ID in token_ids and THINK_END_ID in token_ids:
        start = token_ids.index(THINK_START_ID)
        end = token_ids.index(THINK_END_ID, start + 1)
        reasoning_tokens = end - start - 1
    return {
        "case_id": job["case_id"], "turn": job["turn"],
        "source_round": job["source_round"], "prompt_sha256": job["prompt_sha256"],
        "sampling_seed": job["sampling_seed"], "raw_output": raw,
        "final_output": final_output, "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(token_ids), "reasoning_tokens": reasoning_tokens,
        "thinking_token_budget": BUDGET, "max_output_tokens": MAX_TOKENS,
        "requested_batch_size": batch_size,
        "truncated": (sample.finish_reason == "length" or reasoning_tokens is None
                      or reasoning_tokens >= BUDGET),
        "final_constraint": None,
    }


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


def compare(model: str) -> None:
    selected = selected_jobs(model)
    missing = [job for job in selected if not stage_path(model, job).exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} rerun outputs for {model}")
    staged = {}
    comparison_rows = []
    for job in selected:
        new = json.loads(stage_path(model, job).read_text(encoding="utf-8"))
        for key in ("case_id", "turn", "source_round", "prompt_sha256", "sampling_seed"):
            if new[key] != job[key]:
                raise ValueError(f"Rerun mismatch: {model} {job['case_id']} T{job['turn']}")
        staged[(job["case_id"], job["turn"])] = new
    rows = []
    original_dir = ROOT / "output" / "g1" / model
    replacement_dir = original_dir / ".rerun_16392_g1" / "replacement_view"
    for path in sorted(original_dir.glob("*.json")):
        original = json.loads(path.read_text(encoding="utf-8"))
        answer = json.loads((ROOT / "answer" / "g1" / path.name).read_text(encoding="utf-8"))
        replacement = dict(original)
        replacement["inference_config"] = dict(original["inference_config"])
        replacement["inference_config"]["selected_turn_rerun"] = {
            "turns": TURNS[model], "thinking_token_budget": BUDGET,
            "max_output_tokens": MAX_TOKENS, "same_prompt_and_sampling_seed": True,
            "selection_rule": "Replace each selected turn with its sole 16392-token rerun; no answer-based selection.",
        }
        replacement["turns"] = []
        for previous in original["turns"]:
            key = (path.stem, previous["turn"])
            new = staged.get(key)
            current = new if new is not None else previous
            replacement["turns"].append(current)
            pred = current["final_output"]
            thought_tail = current["raw_output"].split("</think>", 1)[0][-450:]
            conclusions = list(CONCLUSION.finditer(thought_tail))
            conflict = bool(conclusions and pred is not None
                            and int(conclusions[-1].group(1)) != pred)
            rows.append({
                "case_id": path.stem, "source_question_id": original["source_question_id"],
                "turn": current["turn"], "gold_level": answer["gold_level"],
                "accepted_levels": answer["accepted_levels"], "prediction": pred,
                "truncated": current["truncated"], "possible_conclusion_conflict": conflict,
                "correct_accepted": pred in answer["accepted_levels"],
                "correct_exact": pred == answer["gold_level"],
            })
            if new is not None:
                old_pred = previous["final_output"]
                comparison_rows.append({
                    "case_id": path.stem, "turn": previous["turn"],
                    "gold_level": answer["gold_level"],
                    "accepted_levels": answer["accepted_levels"],
                    "old_prediction": old_pred, "new_prediction": pred,
                    "old_correct_accepted": old_pred in answer["accepted_levels"],
                    "new_correct_accepted": pred in answer["accepted_levels"],
                    "old_correct_exact": old_pred == answer["gold_level"],
                    "new_correct_exact": pred == answer["gold_level"],
                    "old_truncated": previous["truncated"],
                    "new_truncated": new["truncated"],
                    "old_invalid_final": old_pred is None,
                    "new_invalid_final": pred is None,
                    "new_reasoning_tokens": new["reasoning_tokens"],
                })
        save(replacement_dir / path.name, replacement)
    if len(rows) != 600 or len(comparison_rows) != len(selected):
        raise ValueError("Incomplete G1 replacement view")
    by_round = defaultdict(list)
    by_level = defaultdict(list)
    for row in rows:
        by_round[row["turn"]].append(row)
        by_level[row["gold_level"]].append(row)
    result = {
        "task": "1_predict", "game": "g1", "model": model,
        "status": "budget_16392_selected_turn_replacement",
        "scoring": {
            "primary": "accuracy_accepted",
            "rule": "Selected turns use their 16392-token rerun; other turns retain first-pass output. Invalid finals count as wrong.",
            "accuracy_exact": "Prediction equals the program opponent's assigned level label.",
            "accuracy_accepted": "Prediction belongs to the case's equivalent-strategy accepted_levels.",
        },
        "coverage": {"expected_cases": 60, "completed_cases": 60,
                     "expected_predictions": 600, "completed_predictions": 600},
        "overall": metrics(rows),
        "rounds": [{"turn": turn, **metrics(group)} for turn, group in sorted(by_round.items())],
        "by_gold_level": [{"gold_level": level, **metrics(group)}
                          for level, group in sorted(by_level.items())],
        "invalid_turns": [f"{r['case_id']}:T{r['turn']}" for r in rows if r["prediction"] is None],
        "truncated_turns": [f"{r['case_id']}:T{r['turn']}" for r in rows if r["truncated"]],
        "possible_conclusion_conflicts": [f"{r['case_id']}:T{r['turn']}" for r in rows
                                          if r["possible_conclusion_conflict"]],
    }
    by_selected_round = defaultdict(list)
    for row in comparison_rows:
        by_selected_round[row["turn"]].append(row)

    def comparison_metrics(group: list[dict]) -> dict:
        return {
            "selected": len(group),
            "old_correct_accepted": sum(r["old_correct_accepted"] for r in group),
            "new_correct_accepted": sum(r["new_correct_accepted"] for r in group),
            "accepted_wrong_to_right": sum(not r["old_correct_accepted"] and r["new_correct_accepted"] for r in group),
            "accepted_right_to_wrong": sum(r["old_correct_accepted"] and not r["new_correct_accepted"] for r in group),
            "old_truncated": sum(r["old_truncated"] for r in group),
            "new_truncated": sum(r["new_truncated"] for r in group),
            "old_invalid_final": sum(r["old_invalid_final"] for r in group),
            "new_invalid_final": sum(r["new_invalid_final"] for r in group),
        }

    comparison = {
        "task": "1_predict", "game": "g1", "model": model,
        "old_thinking_token_budget": 8196, "new_thinking_token_budget": BUDGET,
        "selected_turns": TURNS[model], "same_prompt_and_sampling_seed": True,
        "original_outputs_preserved": True,
        "selection_rule": "Replace selected turns with the high-budget rerun; do not choose by answer.",
        "overall_selected": comparison_metrics(comparison_rows),
        "by_round": [{"turn": turn, **comparison_metrics(group),
                      "replacement_round_correct_accepted": result["rounds"][turn - 1]["correct_accepted"],
                      "replacement_round_accuracy_accepted": result["rounds"][turn - 1]["accuracy_accepted"]}
                     for turn, group in sorted(by_selected_round.items())],
        "rows": comparison_rows,
    }
    save(ROOT / "result" / "g1" / f"{model}-budget-16392.json", result)
    save(ROOT / "result" / "g1" / f"{model}-budget-16392-comparison.json", comparison)
    print(json.dumps({"model": model, "comparison": comparison["overall_selected"],
                      "rounds": comparison["by_round"], "overall": result["overall"]},
                     ensure_ascii=False, indent=2))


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
