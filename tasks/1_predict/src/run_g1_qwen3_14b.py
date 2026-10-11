"""Run independent G1 level-prediction prompts with local Qwen3-14B.

Each GPU process owns a disjoint subset of cases. Outputs are saved after
every batch, so interrupted runs can resume without repeating valid turns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig, StructuredOutputsConfig
from vllm.sampling_params import StructuredOutputsParams


TASK_DIR = Path(__file__).resolve().parents[1]
QUESTION_DIR = TASK_DIR / "question" / "g1"
OUTPUT_DIR = TASK_DIR / "output" / "g1" / "qwen3-14b"
MODEL_PATH = Path("/data/scm/cache/models/Qwen3-14B")
MODEL_NAME = "qwen3-14b"
THINKING_BUDGET = 8192
MAX_OUTPUT_TOKENS = 8256
FORMAT = re.compile(r"[0-5]")
THINK_START_ID = 151667
THINK_END_ID = 151668


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sampling_seed(case_id: str, turn: int) -> int:
    return int(digest(f"predict-g1-qwen3-14b-v1:{case_id}:{turn}")[:8], 16)


def load_existing(path: Path, case_id: str) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("case_id") != case_id or value.get("model") != MODEL_NAME:
        raise ValueError(f"Unexpected existing output metadata: {path}")
    return {int(item["turn"]): item for item in value["turns"]}


def save_case(path: Path, question: dict[str, Any], records: dict[int, dict[str, Any]]) -> None:
    value = {
        "case_id": question["case_id"],
        "task_id": question["task_id"],
        "source_question_id": question["source_question_id"],
        "model": MODEL_NAME,
        "model_path": str(MODEL_PATH),
        "inference_config": {
            "engine": "vllm",
            "thinking": True,
            "thinking_token_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "one_independent_request_per_turn": True,
        },
        "turns": [records[turn] for turn in sorted(records)],
    }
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


def build_jobs(shard_index: int, shard_count: int) -> tuple[dict[str, dict], list[tuple[str, dict]]]:
    questions: dict[str, dict] = {}
    jobs: list[tuple[str, dict]] = []
    files = sorted(QUESTION_DIR.glob("*.json"))
    if len(files) != 60:
        raise ValueError(f"Expected 60 G1 cases, found {len(files)}")
    for index, file in enumerate(files):
        if index % shard_count != shard_index:
            continue
        question = json.loads(file.read_text(encoding="utf-8"))
        case_id = question["case_id"]
        questions[case_id] = question
        existing = load_existing(OUTPUT_DIR / f"{case_id}.json", case_id)
        for item in question["turns"]:
            turn = item["turn"]
            saved = existing.get(turn)
            if (saved is not None and saved.get("prompt_sha256") == digest(item["prompt"])
                    and isinstance(saved.get("final_output"), int)
                    and 0 <= saved["final_output"] <= 5):
                continue
            jobs.append((case_id, item))
    return questions, jobs


def run(shard_index: int, shard_count: int, batch_size: int, limit: int | None,
        constrain_final: bool) -> None:
    questions, jobs = build_jobs(shard_index, shard_count)
    if limit is not None:
        jobs = jobs[:limit]
    print(f"shard {shard_index}/{shard_count}: {len(jobs)} pending prompts", flush=True)
    if not jobs:
        return

    llm = LLM(
        model=str(MODEL_PATH),
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=12288,
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.85,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        structured_outputs_config=(
            StructuredOutputsConfig(reasoning_parser="qwen3", enable_in_reasoning=False)
            if constrain_final else None
        ),
        seed=20261010,
    )
    completed = 0
    invalid = 0
    for offset in range(0, len(jobs), batch_size):
        batch = jobs[offset:offset + batch_size]
        messages = [[{"role": "user", "content": item["prompt"]}] for _, item in batch]
        params = [SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            seed=sampling_seed(case_id, item["turn"]),
            thinking_token_budget=THINKING_BUDGET,
            max_tokens=MAX_OUTPUT_TOKENS,
            skip_special_tokens=False,
            structured_outputs=(StructuredOutputsParams(regex="[0-5]")
                                if constrain_final else None),
        ) for case_id, item in batch]
        outputs = llm.chat(
            messages,
            sampling_params=params,
            chat_template_kwargs={"enable_thinking": True},
            use_tqdm=False,
        )
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM returned an unexpected number of outputs")

        touched: set[str] = set()
        updates: dict[str, dict[int, dict[str, Any]]] = {}
        for (case_id, item), output in zip(batch, outputs):
            sample = output.outputs[0]
            raw = sample.text
            final_text = raw.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
            final_output = int(final_text) if FORMAT.fullmatch(final_text) else None
            if final_output is None:
                invalid += 1
                print(f"invalid final output: {case_id} turn {item['turn']}: {final_text!r}", flush=True)
            record = {
                "turn": item["turn"],
                "source_round": item["source_round"],
                "prompt_sha256": digest(item["prompt"]),
                "sampling_seed": sampling_seed(case_id, item["turn"]),
                "raw_output": raw,
                "final_output": final_output,
                "finish_reason": sample.finish_reason,
                "prompt_tokens": len(output.prompt_token_ids),
                "generated_tokens": len(sample.token_ids),
                "reasoning_tokens": reasoning_token_count(sample.token_ids),
                "final_constraint": "regex:[0-5]" if constrain_final else None,
            }
            if case_id not in updates:
                updates[case_id] = load_existing(OUTPUT_DIR / f"{case_id}.json", case_id)
            previous = updates[case_id].get(item["turn"])
            if previous is not None and previous.get("final_output") is None:
                record["previous_format_failure"] = previous
            updates[case_id][item["turn"]] = record
            touched.add(case_id)
            completed += 1

        for case_id in touched:
            save_case(OUTPUT_DIR / f"{case_id}.json", questions[case_id], updates[case_id])
        print(f"shard {shard_index}: {completed}/{len(jobs)} done; invalid={invalid}", flush=True)
    if invalid:
        raise RuntimeError(f"{invalid} prompts did not produce a single digit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--constrain-final", action="store_true",
                        help="Constrain only the post-thinking answer to a digit")
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.shard_count):
        parser.error("shard-index must be within shard-count")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size and limit must be positive")
    run(args.shard_index, args.shard_count, args.batch_size, args.limit,
        args.constrain_final)


if __name__ == "__main__":
    main()
