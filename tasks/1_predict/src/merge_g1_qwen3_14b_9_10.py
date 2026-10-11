"""Validate staged G1 turns 9–10, replace old turns, and regenerate result."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from evaluate import evaluate


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".rerun_g1_qwen3_14b_9_10"
QUESTIONS = ROOT / "question" / "g1"
OUTPUT = ROOT / "output" / "g1" / "qwen3-14b"
CONCLUSION = re.compile(
    r"(?i)(?:final answer is|the answer is|answer is|"
    r"(?:fixed |correct )?(?:cognitive )?level is|"
    r"conclude (?:that )?(?:it is )?level|"
    r"(?:I(?:'ll| will)\s+)?(?:go with|settle on|choose)\s+(?:level\s*)?)"
    r"\s*(?:level\s*)?([0-5])\b"
)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def hash_turns(turns: list[dict]) -> str:
    payload = json.dumps(turns, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def discarded_attempt(attempt: dict) -> dict:
    record = {key: value for key, value in attempt.items() if key != "accepted"}
    # The worker's validation flag is provenance, not the final selection decision.
    record["worker_accepted"] = attempt["accepted"]
    record["selected_for_result"] = False
    return record


def staged_record(case_id: str, question_turn: dict) -> dict:
    turn = question_turn["turn"]
    stage = read_json(STAGE / f"{case_id}-T{turn:02d}.json")
    expected_hash = hashlib.sha256(question_turn["prompt"].encode("utf-8")).hexdigest()
    if (stage["case_id"], stage["turn"], stage["source_round"], stage["prompt_sha256"]) != (
        case_id, turn, question_turn["source_round"], expected_hash
    ):
        raise ValueError(f"Stage/question mismatch: {case_id} T{turn}")
    attempts = stage["attempts"]
    selected_index = None
    selected_conclusion = None
    for index, item in enumerate(attempts):
        thought = item["raw_output"].split("</think>", 1)[0]
        matches = list(CONCLUSION.finditer(thought[-450:]))
        conclusion = int(matches[-1].group(1)) if matches else None
        digit = item["final_output"]
        acceptable = (
            item["reasoning_tokens"] is not None
            and item["reasoning_tokens"] < item["thinking_token_budget"]
            and type(digit) is int and digit in range(6)
            and item["finish_reason"] == "stop"
            and (conclusion is None or conclusion == digit)
        )
        if acceptable:
            selected_index = index
            selected_conclusion = conclusion
            break
    if selected_index is None:
        raise ValueError(f"Stage has no valid attempt: {case_id} T{turn}")
    attempt = attempts[selected_index]
    digit = attempt["final_output"]
    if type(digit) is not int or digit not in range(6):
        raise ValueError(f"Invalid digit: {case_id} T{turn}")
    raw_final = attempt["raw_output"].rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
    if raw_final != str(digit):
        raise ValueError(f"Raw output mismatch: {case_id} T{turn}")
    if attempt["reasoning_tokens"] >= attempt["thinking_token_budget"]:
        raise ValueError(f"Thinking budget reached: {case_id} T{turn}")
    return {
        "turn": turn,
        "source_round": question_turn["source_round"],
        "prompt_sha256": expected_hash,
        "sampling_seed": attempt["sampling_seed"],
        "raw_output": attempt["raw_output"],
        "final_output": digit,
        "finish_reason": attempt["finish_reason"],
        "prompt_tokens": attempt["prompt_tokens"],
        "generated_tokens": attempt["generated_tokens"],
        "reasoning_tokens": attempt["reasoning_tokens"],
        "thinking_token_budget": attempt["thinking_token_budget"],
        "explicit_thinking_conclusion": selected_conclusion,
        "final_constraint": None,
        "discarded_rerun_attempts": [
            discarded_attempt(item)
            for index, item in enumerate(attempts)
            if index != selected_index
        ],
    }


def main() -> None:
    question_paths = sorted(QUESTIONS.glob("*.json"))
    if len(question_paths) != 60:
        raise ValueError("Expected 60 cases")
    expected_stage = {
        f"{path.stem}-T{turn:02d}.json" for path in question_paths for turn in (9, 10)
    }
    actual_stage = {path.name for path in STAGE.glob("*.json")}
    if actual_stage != expected_stage:
        raise ValueError(f"Incomplete stage: missing={sorted(expected_stage - actual_stage)}")

    merged = {}
    old_first_eight = {}
    for path in question_paths:
        question = read_json(path)
        old = read_json(OUTPUT / path.name)
        if old["case_id"] != path.stem or old["model"] != "qwen3-14b":
            raise ValueError(f"Existing output mismatch: {path.stem}")
        if len(old["turns"]) != 10 or len(question["turns"]) != 10:
            raise ValueError(f"Unexpected turn count: {path.stem}")
        first_eight = old["turns"][:8]
        old_first_eight[path.name] = hash_turns(first_eight)
        records = [staged_record(path.stem, question["turns"][turn - 1]) for turn in (9, 10)]
        old["turns"] = first_eight + records
        old["inference_config"]["turn_9_10_rerun"] = {
            "initial_thinking_token_budget": 8192,
            "fallback_thinking_token_budget": 16384,
            "max_output_tokens_by_budget": {"8192": 8256, "16384": 16448},
            "max_model_len": 24576,
            "fallback_when": "budget reached, invalid final format, or explicit conclusion disagrees with final digit",
            "final_constraint": None,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "independent_requests": True,
        }
        merged[path.name] = old

    # All 120 staged records are validated before replacing any original file.
    for name, document in merged.items():
        destination = OUTPUT / name
        with NamedTemporaryFile("w", encoding="utf-8", dir=OUTPUT, delete=False) as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            temporary = Path(stream.name)
        os.replace(temporary, destination)

    for name, original_hash in old_first_eight.items():
        current_hash = hash_turns(read_json(OUTPUT / name)["turns"][:8])
        if current_hash != original_hash:
            raise RuntimeError(f"Turns 1–8 changed: {name}")

    result_path, result = evaluate("g1", "qwen3-14b")
    with NamedTemporaryFile("w", encoding="utf-8", dir=result_path.parent, delete=False) as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, result_path)
    shutil.rmtree(STAGE)
    print(f"Updated {len(merged)} output cases and {result_path}")
    print(json.dumps({"coverage": result["coverage"], "overall": result["overall"], "rounds_8_10": result["rounds"][7:10]}, indent=2))


if __name__ == "__main__":
    main()
