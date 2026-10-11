"""Rerun G1 turns 9–10, using 16,384 thinking tokens when 8,192 is insufficient.

Four processes can run concurrently, each with a distinct visible GPU and shard.
This script writes only to the staging directory. Merge after all four shards finish.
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
QUESTIONS = ROOT / "question" / "g1"
STAGE = ROOT / ".rerun_g1_qwen3_14b_9_10"
MODEL = "/data/scm/cache/models/Qwen3-14B"
THINK_START_ID = 151667
THINK_END_ID = 151668
CONCLUSION = re.compile(
    r"(?i)(?:final answer is|the answer is|answer is|"
    r"(?:fixed |correct )?(?:cognitive )?level is|"
    r"conclude (?:that )?(?:it is )?level|"
    r"(?:I(?:'ll| will)\s+)?(?:go with|settle on|choose)\s+(?:level\s*)?)"
    r"\s*(?:level\s*)?([0-5])\b"
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def seed(case_id: str, turn: int, budget: int, attempt_number: int) -> int:
    key = f"predict-g1-qwen3-14b-rerun-v2:{case_id}:{turn}:{budget}:{attempt_number}"
    return int(digest(key)[:8], 16)


def stage_path(case_id: str, turn: int) -> Path:
    return STAGE / f"{case_id}-T{turn:02d}.json"


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def reasoning_token_count(token_ids: list[int]) -> int | None:
    if THINK_START_ID not in token_ids or THINK_END_ID not in token_ids:
        return None
    start = token_ids.index(THINK_START_ID)
    end = token_ids.index(THINK_END_ID, start + 1)
    return end - start - 1


def explicit_conclusion(thought: str) -> int | None:
    matches = list(CONCLUSION.finditer(thought[-450:]))
    return int(matches[-1].group(1)) if matches else None


def capture(case_id: str, turn: int, budget: int, attempt_number: int, output) -> dict:
    sample = output.outputs[0]
    raw = sample.text
    final_text = raw.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
    final_digit = int(final_text) if re.fullmatch(r"[0-5]", final_text) else None
    thought = raw.split("</think>", 1)[0].replace("<think>", "", 1).strip()
    conclusion = explicit_conclusion(thought)
    thinking_tokens = reasoning_token_count(sample.token_ids)
    accepted = (
        thinking_tokens is not None
        and thinking_tokens < budget
        and final_digit is not None
        and sample.finish_reason == "stop"
        and (conclusion is None or conclusion == final_digit)
    )
    return {
        "thinking_token_budget": budget,
        "attempt_number": attempt_number,
        "sampling_seed": seed(case_id, turn, budget, attempt_number),
        "raw_output": raw,
        "final_output": final_digit,
        "final_text": final_text,
        "explicit_thinking_conclusion": conclusion,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(sample.token_ids),
        "reasoning_tokens": thinking_tokens,
        "accepted": accepted,
    }


def load_jobs(shard_index: int, shard_count: int) -> list[dict]:
    files = sorted(QUESTIONS.glob("*.json"))
    if len(files) != 60:
        raise ValueError(f"Expected 60 G1 cases, found {len(files)}")
    jobs = []
    for index, path in enumerate(files):
        if index % shard_count != shard_index:
            continue
        question = json.loads(path.read_text(encoding="utf-8"))
        for item in question["turns"]:
            turn = item["turn"]
            if turn not in (9, 10):
                continue
            job = {
                "case_id": question["case_id"],
                "turn": turn,
                "source_round": item["source_round"],
                "prompt_sha256": digest(item["prompt"]),
                "prompt": item["prompt"],
            }
            file = stage_path(job["case_id"], turn)
            if file.exists():
                staged = json.loads(file.read_text(encoding="utf-8"))
                for key in ("case_id", "turn", "source_round", "prompt_sha256"):
                    if staged[key] != job[key]:
                        raise ValueError(f"Stale stage record: {file}")
                job["attempts"] = staged["attempts"]
            else:
                job["attempts"] = []
            jobs.append(job)
    return jobs


def checkpoint(job: dict) -> None:
    save(stage_path(job["case_id"], job["turn"]), {
        key: job[key] for key in ("case_id", "turn", "source_round", "prompt_sha256", "attempts")
    })


def run_batch(llm: LLM, jobs: list[dict], budget: int) -> None:
    messages = [[{"role": "user", "content": job["prompt"]}] for job in jobs]
    params = [SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        seed=seed(job["case_id"], job["turn"], budget, len(job["attempts"])),
        thinking_token_budget=budget,
        max_tokens=budget + 64,
        skip_special_tokens=False,
    ) for job in jobs]
    outputs = llm.chat(
        messages,
        sampling_params=params,
        chat_template_kwargs={"enable_thinking": True},
        use_tqdm=False,
    )
    if len(outputs) != len(jobs):
        raise RuntimeError("Unexpected vLLM batch size")
    for job, output in zip(jobs, outputs, strict=True):
        attempt = capture(job["case_id"], job["turn"], budget, len(job["attempts"]), output)
        job["attempts"].append(attempt)
        checkpoint(job)
        print(
            f"{job['case_id']} T{job['turn']} budget={budget} "
            f"think={attempt['reasoning_tokens']} final={attempt['final_output']} "
            f"conclusion={attempt['explicit_thinking_conclusion']} "
            f"accepted={attempt['accepted']}",
            flush=True,
        )


def run(shard_index: int, shard_count: int, batch_size: int) -> None:
    jobs = load_jobs(shard_index, shard_count)
    if all(any(a["accepted"] for a in job["attempts"]) for job in jobs):
        print(f"shard {shard_index}: all {len(jobs)} jobs already accepted", flush=True)
        return
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=24576,
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.85,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        seed=20261010,
    )
    first = [job for job in jobs if not job["attempts"]]
    print(f"shard {shard_index}: {len(first)} first passes", flush=True)
    for offset in range(0, len(first), batch_size):
        run_batch(llm, first[offset:offset + batch_size], 8192)

    # A budget hit, invalid final answer, or explicit conclusion conflict triggers
    # a fresh inference at 16,384. Keep all attempts in the stage for audit.
    for retry in range(3):
        pending = [
            job for job in jobs
            if not any(a["accepted"] for a in job["attempts"])
            and sum(a["thinking_token_budget"] == 16384 for a in job["attempts"]) == retry
        ]
        if not pending:
            continue
        print(f"shard {shard_index}: 16,384 retry {retry + 1}: {len(pending)}", flush=True)
        for offset in range(0, len(pending), max(1, batch_size // 2)):
            run_batch(llm, pending[offset:offset + max(1, batch_size // 2)], 16384)
    unresolved = [f"{job['case_id']}:T{job['turn']}" for job in jobs if not any(a["accepted"] for a in job["attempts"])]
    print(f"shard {shard_index}: accepted {len(jobs) - len(unresolved)}/{len(jobs)}", flush=True)
    if unresolved:
        raise RuntimeError(f"Unresolved outputs: {unresolved}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.batch_size < 1:
        parser.error("Invalid shard or batch size")
    run(args.shard_index, args.shard_count, args.batch_size)


if __name__ == "__main__":
    main()
