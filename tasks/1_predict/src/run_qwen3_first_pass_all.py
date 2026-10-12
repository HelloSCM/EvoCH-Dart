"""Run Qwen3 1.7B/4B/8B/30B-A3B first passes across all eight games.

Each GPU loads one model once and handles disjoint cases from all games. Each
turn is an independent chat request. Records are saved immediately after each
batch; truncated or invalid answers are never retried automatically.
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
MODELS = {
    "qwen3-1.7b": "/data/scm25/model/Qwen/Qwen3-1.7B",
    "qwen3-4b": "/data/scm25/model/Qwen/Qwen3-4B",
    "qwen3-8b": "/data/scm25/model/Qwen/Qwen3-8B",
    "qwen3-30b-a3b": "/data/scm25/model/Qwen/Qwen3-30B-A3B",
}
CASE_COUNTS = {"g1": 60, "g2": 6, "g3": 120, "g4": 60, "g5": 60,
               "g6": 60, "g7": 6, "g8": 6}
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


def stage_path(job: dict, model: str) -> Path:
    return (ROOT / "output" / job["game"] / model / ".staging_8196"
            / f"{job['case_id']}-T{job['turn']:02d}.json")


def jobs() -> list[dict]:
    result = []
    for game, expected_cases in CASE_COUNTS.items():
        paths = sorted((ROOT / "question" / game).glob("*.json"))
        if len(paths) != expected_cases:
            raise ValueError(f"Expected {expected_cases} {game} cases, found {len(paths)}")
        for path in paths:
            question = json.loads(path.read_text(encoding="utf-8"))
            if question["case_id"] != path.stem or len(question["turns"]) != 10:
                raise ValueError(f"Unexpected question case: {path}")
            for item in question["turns"]:
                result.append({
                    "game": game,
                    "case_id": question["case_id"],
                    "turn": item["turn"],
                    "source_round": item["source_round"],
                    "prompt": item["prompt"],
                    "prompt_sha256": digest(item["prompt"]),
                })
    if len(result) != 3780:
        raise ValueError(f"Expected 3780 turns, found {len(result)}")
    return result


def seed(job: dict, model: str) -> int:
    key = f"predict-{job['game']}-{model}-8196-v1:{job['case_id']}:{job['turn']}"
    return int(digest(key)[:8], 16)


def capture(job: dict, model: str, output, batch_size: int) -> dict:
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
        "sampling_seed": seed(job, model),
        "raw_output": raw,
        "final_output": final_output,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(token_ids),
        "reasoning_tokens": reasoning_tokens,
        "thinking_token_budget": BUDGET,
        "requested_batch_size": batch_size,
        "truncated": truncated,
        "final_constraint": None,
    }


def run(model: str, shard_index: int, shard_count: int, batch_size: int) -> None:
    all_jobs = jobs()
    case_keys = sorted({(job["game"], job["case_id"]) for job in all_jobs})
    selected_cases = {key for index, key in enumerate(case_keys)
                      if index % shard_count == shard_index}
    pending = [job for job in all_jobs if (job["game"], job["case_id"]) in selected_cases
               and not stage_path(job, model).exists()]
    print(f"{model} shard {shard_index}/{shard_count}: {len(pending)} pending", flush=True)
    if not pending:
        return
    llm = LLM(
        model=MODELS[model],
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=12288,
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.95,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        seed=20261010,
        **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
    )
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        params = [SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
            seed=seed(job, model), thinking_token_budget=BUDGET,
            max_tokens=MAX_TOKENS, skip_special_tokens=False,
        ) for job in batch]
        outputs = llm.chat(
            [[{"role": "user", "content": job["prompt"]}] for job in batch],
            sampling_params=params,
            chat_template_kwargs={"enable_thinking": True},
            use_tqdm=False,
        )
        for job, output in zip(batch, outputs, strict=True):
            record = capture(job, model, output, batch_size)
            save(stage_path(job, model), record)
            print(f"{job['game']} {job['case_id']} T{job['turn']}: "
                  f"final={record['final_output']} truncated={record['truncated']}",
                  flush=True)
        print(f"{model} shard {shard_index}: {min(offset + len(batch), len(pending))}"
              f"/{len(pending)} saved", flush=True)


def merge(model: str, batch_size: int, shard_count: int) -> None:
    all_jobs = jobs()
    missing = [job for job in all_jobs if not stage_path(job, model).exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} staged turns for {model}")
    by_game_case: dict[tuple[str, str], list[dict]] = {}
    by_game: dict[str, list[dict]] = {}
    batch_size_counts: dict[int | None, int] = {}
    for job in all_jobs:
        record = json.loads(stage_path(job, model).read_text(encoding="utf-8"))
        for key in ("turn", "source_round", "prompt_sha256"):
            if record[key] != job[key]:
                raise ValueError(f"Stale stage record: {job['case_id']} T{job['turn']}")
        by_game_case.setdefault((job["game"], job["case_id"]), []).append(record)
        by_game.setdefault(job["game"], []).append(record)
        batch_size = record.get("requested_batch_size")
        batch_size_counts[batch_size] = batch_size_counts.get(batch_size, 0) + 1
    if model == "qwen3-8b" and batch_size_counts != {None: 320, 32: 3460}:
        raise ValueError(f"Unexpected 8B batch-size history: {batch_size_counts}")
    if model == "qwen3-30b-a3b" and batch_size_counts != {16: 160, 24: 3620}:
        raise ValueError(f"Unexpected 30B-A3B batch-size history: {batch_size_counts}")
    for (game, case_id), turns in by_game_case.items():
        question = json.loads((ROOT / "question" / game / f"{case_id}.json")
                              .read_text(encoding="utf-8"))
        save(ROOT / "output" / game / model / f"{case_id}.json", {
            "case_id": case_id,
            "task_id": question["task_id"],
            "source_question_id": question["source_question_id"],
            "model": model,
            "model_path": MODELS[model],
            "inference_config": {
                "engine": "vllm", "thinking": True,
                "thinking_token_budget": BUDGET, "max_output_tokens": MAX_TOKENS,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "max_model_len": 12288, "gpu_memory_utilization": 0.95,
                "tensor_parallel_size": 1, "data_parallel_workers": shard_count,
                "max_num_seqs_per_worker": batch_size,
                **({"batch_size_note": "The first 320 staged turns used batch size 16; "
                                      "resumed turns used 32."}
                   if model == "qwen3-8b" else {}),
                **({"batch_size_note": "The first 160 staged turns used batch size 16; "
                                      "resumed turns used 24."}
                   if model == "qwen3-30b-a3b" else {}),
                "sampler_backend": "pytorch_native (VLLM_USE_FLASHINFER_SAMPLER=0)",
                **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
                "one_independent_request_per_turn": True,
                "automatic_retry": False,
            },
            "turns": turns,
        })
    total_truncated = 0
    total_invalid = 0
    for game, records in by_game.items():
        truncated = sum(record["truncated"] for record in records)
        invalid = sum(record["final_output"] is None for record in records)
        total_truncated += truncated
        total_invalid += invalid
        save(ROOT / "output" / game / model / ".staging_8196" / "summary.json", {
            "cases": CASE_COUNTS[game],
            "turns": len(records),
            "truncated": truncated,
            "invalid_final": invalid,
        })
        print(f"{model} {game}: {len(records)} turns, "
              f"{truncated} truncated, {invalid} invalid", flush=True)
    print(f"{model} total: {len(all_jobs)} turns, "
          f"{total_truncated} truncated, {total_invalid} invalid", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(args.model, args.batch_size, args.shard_count)
    elif args.shard_index is None or not 0 <= args.shard_index < args.shard_count:
        parser.error("Valid --shard-index required unless --merge is set")
    else:
        run(args.model, args.shard_index, args.shard_count, args.batch_size)


if __name__ == "__main__":
    main()
