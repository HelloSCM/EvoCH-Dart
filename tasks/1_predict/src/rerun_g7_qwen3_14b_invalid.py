"""Rerun the two invalid G7 first-pass answers at 16392 thinking tokens.

The original first-pass outputs are never modified. Each rerun is staged
individually and compared with its paired 8196-token output after completion.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig

from run_g7_qwen3_14b import ROOT, OUTPUT, MODEL, jobs, save


STAGE = OUTPUT / ".rerun_16392_invalid"
BUDGET = 16392
MAX_TOKENS = BUDGET + 64
THINK_START_ID = 151667
THINK_END_ID = 151668


def stage_path(job: dict) -> Path:
    return STAGE / f"{job['case_id']}-T{job['turn']:02d}.json"


def selected_jobs() -> list[dict]:
    selected = []
    for job in jobs():
        original = json.loads((OUTPUT / f"{job['case_id']}.json").read_text(encoding="utf-8"))
        previous = original["turns"][job["turn"] - 1]
        if previous["prompt_sha256"] != job["prompt_sha256"]:
            raise ValueError(f"Prompt changed: {job['case_id']} T{job['turn']}")
        if previous["final_output"] is not None:
            continue
        job["sampling_seed"] = previous["sampling_seed"]
        job["old_prediction"] = previous["final_output"]
        selected.append(job)
    if {(job["case_id"], job["turn"]) for job in selected} != {
            ("G7-Q01-C01", 6), ("G7-Q01-C01", 10)}:
        raise ValueError(f"Expected two invalid turns, found {selected}")
    return selected


def capture(job: dict, output) -> dict:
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
    truncated = (sample.finish_reason == "length" or reasoning_tokens is None
                 or reasoning_tokens >= BUDGET)
    return {
        "case_id": job["case_id"], "turn": job["turn"],
        "source_round": job["source_round"],
        "prompt_sha256": job["prompt_sha256"],
        "sampling_seed": job["sampling_seed"],
        "thinking_token_budget": BUDGET,
        "max_output_tokens": MAX_TOKENS,
        "raw_output": raw,
        "final_output": final_output,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(token_ids),
        "reasoning_tokens": reasoning_tokens,
        "truncated": truncated,
        "final_constraint": None,
    }


def run(shard_index: int, shard_count: int, batch_size: int) -> None:
    selected = [job for index, job in enumerate(selected_jobs())
                if index % shard_count == shard_index and not stage_path(job).exists()]
    print(f"shard {shard_index}/{shard_count}: {len(selected)} pending", flush=True)
    if not selected:
        return
    llm = LLM(
        model=MODEL, tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=24576, max_num_seqs=batch_size,
        gpu_memory_utilization=0.95,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        seed=20261010,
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
            chat_template_kwargs={"enable_thinking": True},
            use_tqdm=False,
        )
        for job, output in zip(batch, outputs, strict=True):
            record = capture(job, output)
            save(stage_path(job), record)
            print(f"{job['case_id']} T{job['turn']}: "
                  f"old={job['old_prediction']} new={record['final_output']} "
                  f"thinking={record['reasoning_tokens']} truncated={record['truncated']}", flush=True)


def compare() -> None:
    selected = selected_jobs()
    missing = [job for job in selected if not stage_path(job).exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} rerun records")
    rows = []
    for job in selected:
        new = json.loads(stage_path(job).read_text(encoding="utf-8"))
        for key in ("case_id", "turn", "source_round", "prompt_sha256", "sampling_seed"):
            if new[key] != job[key]:
                raise ValueError(f"Rerun mismatch: {job['case_id']} T{job['turn']}")
        answer = json.loads((ROOT / "answer" / "g7" / f"{job['case_id']}.json").read_text(encoding="utf-8"))
        accepted = answer["accepted_levels"]
        gold = answer["gold_level"]
        rows.append({
            "case_id": job["case_id"], "turn": job["turn"],
            "old_prediction": job["old_prediction"],
            "new_prediction": new["final_output"],
            "old_correct": job["old_prediction"] == gold,
            "new_correct": new["final_output"] == gold,
            "old_accepted": job["old_prediction"] in accepted,
            "new_accepted": new["final_output"] in accepted,
            "new_truncated": new["truncated"],
            "new_reasoning_tokens": new["reasoning_tokens"],
        })
    by_round = defaultdict(list)
    for row in rows:
        by_round[row["turn"]].append(row)
    old_correct = sum(row["old_correct"] for row in rows)
    new_correct = sum(row["new_correct"] for row in rows)
    first_pass = json.loads((ROOT / "result" / "g7" / "qwen3-14b-first-pass.json").read_text(encoding="utf-8"))
    first_pass_rounds = {row["turn"]: row for row in first_pass["rounds"]}
    net_change = new_correct - old_correct
    report = {
        "task": "1_predict", "game": "g7", "model": "qwen3-14b",
        "comparison": "8196 vs 16392 thinking tokens on the two invalid G7 first-pass answers",
        "primary_metric": "strict accuracy against gold_level",
        "same_prompt_and_sampling_seed": True,
        "original_outputs_preserved": True,
        "selected": len(rows),
        "old_correct": old_correct, "new_correct": new_correct,
        "old_accepted": sum(row["old_accepted"] for row in rows),
        "new_accepted": sum(row["new_accepted"] for row in rows),
        "net_correct_change": net_change,
        "wrong_to_right": sum(not row["old_correct"] and row["new_correct"] for row in rows),
        "right_to_wrong": sum(row["old_correct"] and not row["new_correct"] for row in rows),
        "new_truncated": sum(row["new_truncated"] for row in rows),
        "new_invalid_final": sum(row["new_prediction"] is None for row in rows),
        "projected_all_60_exact_correct": first_pass["overall"]["correct_exact"] + net_change,
        "projected_all_60_exact_accuracy": round(
            (first_pass["overall"]["correct_exact"] + net_change) / 60, 6),
        "by_round": [
            {"turn": turn, "selected": len(group),
             "old_correct": sum(row["old_correct"] for row in group),
             "new_correct": sum(row["new_correct"] for row in group),
             "new_truncated": sum(row["new_truncated"] for row in group),
             "projected_round_exact_correct": (first_pass_rounds[turn]["correct_exact"]
                                         + sum(row["new_correct"] - row["old_correct"] for row in group)),
             "projected_round_exact_accuracy": round(
                 (first_pass_rounds[turn]["correct_exact"]
                  + sum(row["new_correct"] - row["old_correct"] for row in group)) / 6, 6)}
            for turn, group in sorted(by_round.items())
        ],
        "rows": rows,
    }
    destination = ROOT / "result" / "g7" / "qwen3-14b-budget-16392-invalid-comparison.json"
    save(destination, report)
    print(destination)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare()
    elif args.shard_index is None or not 0 <= args.shard_index < args.shard_count:
        parser.error("Valid --shard-index required unless --compare is set")
    else:
        run(args.shard_index, args.shard_count, args.batch_size)


if __name__ == "__main__":
    main()
