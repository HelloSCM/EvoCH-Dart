"""Run G3 prediction on disjoint GPUs, then merge first-pass outputs.

Each shard writes one JSON per independent turn to a staging directory. No
automatic retry is performed when reasoning reaches the 8196-token budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "question" / "g3"
OUTPUT = ROOT / "output" / "g3" / "qwen3-14b"
STAGE = OUTPUT / ".staging_8196"
MODEL = "/data/scm25/model/Qwen/Qwen3-14B"
BUDGET = 8196
MAX_TOKENS = BUDGET + 64
THINK_START_ID = 151667
THINK_END_ID = 151668


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def stage_path(case_id: str, turn: int) -> Path:
    return STAGE / f"{case_id}-T{turn:02d}.json"


def jobs() -> list[dict]:
    paths = sorted(QUESTIONS.glob("*.json"))
    if len(paths) != 120:
        raise ValueError(f"Expected 120 G3 cases, found {len(paths)}")
    result = []
    for path in paths:
        question = json.loads(path.read_text(encoding="utf-8"))
        for item in question["turns"]:
            result.append({
                "case_id": question["case_id"],
                "turn": item["turn"],
                "source_round": item["source_round"],
                "prompt": item["prompt"],
                "prompt_sha256": digest(item["prompt"]),
            })
    if len(result) != 1200:
        raise ValueError(f"Expected 1200 G3 turns, found {len(result)}")
    return result


def seed(job: dict) -> int:
    return int(digest(f"predict-g3-qwen3-14b-8196-v1:{job['case_id']}:{job['turn']}")[:8], 16)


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
        "turn": job["turn"],
        "source_round": job["source_round"],
        "prompt_sha256": job["prompt_sha256"],
        "sampling_seed": seed(job),
        "raw_output": raw,
        "final_output": final_output,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(token_ids),
        "reasoning_tokens": reasoning_tokens,
        "thinking_token_budget": BUDGET,
        "truncated": truncated,
        "final_constraint": None,
    }


def run(shard_index: int, shard_count: int, batch_size: int, limit: int | None) -> None:
    case_ids = sorted({job["case_id"] for job in jobs()})
    shard_cases = {case_id for index, case_id in enumerate(case_ids)
                   if index % shard_count == shard_index}
    selected = [job for job in jobs() if job["case_id"] in shard_cases]
    selected = [job for job in selected if not stage_path(job["case_id"], job["turn"]).exists()]
    if limit is not None:
        selected = selected[:limit]
    print(f"shard {shard_index}/{shard_count}: {len(selected)} pending", flush=True)
    if not selected:
        return
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=12288,
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.95,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        seed=20261010,
    )
    for offset in range(0, len(selected), batch_size):
        batch = selected[offset:offset + batch_size]
        params = [SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
            seed=seed(job), thinking_token_budget=BUDGET,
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
            save(stage_path(job["case_id"], job["turn"]), record)
            print(f"{job['case_id']} T{job['turn']}: final={record['final_output']} "
                  f"reasoning={record['reasoning_tokens']} truncated={record['truncated']}", flush=True)


def merge() -> None:
    all_jobs = jobs()
    missing = [job for job in all_jobs if not stage_path(job["case_id"], job["turn"]).exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} staged turns")
    by_case: dict[str, list[dict]] = {}
    for job in all_jobs:
        record = json.loads(stage_path(job["case_id"], job["turn"]).read_text(encoding="utf-8"))
        for key in ("turn", "source_round", "prompt_sha256"):
            if record[key] != job[key]:
                raise ValueError(f"Stale stage record: {job['case_id']} T{job['turn']}")
        by_case.setdefault(job["case_id"], []).append(record)
    for case_id, turns in by_case.items():
        question = json.loads((QUESTIONS / f"{case_id}.json").read_text(encoding="utf-8"))
        save(OUTPUT / f"{case_id}.json", {
            "case_id": case_id,
            "task_id": question["task_id"],
            "source_question_id": question["source_question_id"],
            "model": "qwen3-14b",
            "model_path": MODEL,
            "inference_config": {
                "engine": "vllm", "thinking": True,
                "thinking_token_budget": BUDGET, "max_output_tokens": MAX_TOKENS,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "max_model_len": 12288, "gpu_memory_utilization": 0.95,
                "tensor_parallel_size": 1, "data_parallel_workers": 10,
                "max_num_seqs_per_worker": 16,
                "sampler_backend": "pytorch_native (VLLM_USE_FLASHINFER_SAMPLER=0)",
                "one_independent_request_per_turn": True,
                "automatic_retry": False,
            },
            "turns": turns,
        })
    records = [record for turns in by_case.values() for record in turns]
    summary = {
        "cases": len(by_case), "turns": len(records),
        "truncated": sum(record["truncated"] for record in records),
        "invalid_final": sum(record["final_output"] is None for record in records),
        "truncated_turns": [f"{case_id}:T{record['turn']}" for case_id, turns in by_case.items()
                            for record in turns if record["truncated"]],
    }
    save(STAGE / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge()
    elif args.shard_index is None or not 0 <= args.shard_index < args.shard_count:
        parser.error("Valid --shard-index required unless --merge is set")
    else:
        run(args.shard_index, args.shard_count, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
