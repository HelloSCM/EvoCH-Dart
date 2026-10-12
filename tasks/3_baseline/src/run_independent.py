"""Run the independent direct-play baseline on Qwen3 models with one GPU per worker.

All generated artifacts live under tasks/3_baseline/independent/output. Each
worker takes whole cases from a shared queue, so slow games do not leave fixed
GPU shards idle. Re-running skips complete case files and fills missing ones.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "tasks" / "3_baseline" / "independent"
OUTPUT = ROOT / "output"
BENCHMARK = PROJECT / "benchmark"
MODELS = {
    "qwen3-4b": "/data/scm25/model/Qwen/Qwen3-4B",
    "qwen3-8b": "/data/scm25/model/Qwen/Qwen3-8B",
    "qwen3-14b": "/data/scm25/model/Qwen/Qwen3-14B",
    "qwen3-30b-a3b": "/data/scm25/model/Qwen/Qwen3-30B-A3B",
}
GAME_DIRS = {
    "g1": "G1_matrix_game",
    "g2": "G2_gap_bonus_number_choice",
    "g3": "G3_kuhn_poker",
    "g4": "G4_colonel_blotto",
    "g5": "G5_private_value_auction",
    "g6": "G6_common_value_auction",
    "g7": "G7_beauty_contest",
    "g8": "G8_threshold_public_goods",
}
THINK_START_ID = 151667
THINK_END_ID = 151668
BUDGET = 8192
MAX_TOKENS = BUDGET + 128


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_for(model: str, game: str, case: str, step: str,
             namespace: str = "independent") -> int:
    return int(digest(f"{namespace}-v1:{model}:{game}:{case}:{step}")[:8], 16)


def allocations(n: int, m: int) -> list[list[int]]:
    return [list(values) for values in itertools.product(range(n + 1), repeat=m)
            if sum(values) == n]


def action_text(action: Any) -> str:
    return json.dumps(action, separators=(",", ":")) if isinstance(action, list) else str(action)


def legal_actions(game: str, source: dict[str, Any], index: int) -> list[Any]:
    row = source["rounds"][index]
    if game == "g1":
        return source["player_1_actions"]
    if game == "g2":
        low, high = row["range"]
        return list(range(low, high + 1))
    if game == "g4":
        return allocations(row["resources_per_player"], row["battlefield_count"])
    if game == "g5":
        return list(range(row["private_values"]["player_1"]))
    if game == "g6":
        return list(range(101))
    if game == "g7":
        low, high = row["range"]
        return list(range(low, high + 1))
    if game == "g8":
        return list(range(row["contribution_range"][1] + 1))
    raise ValueError(game)


def parse_action(text: str, choices: list[Any]) -> Any | None:
    for action in choices:
        if text == action_text(action):
            return action
    return None


def capture(output: Any, prompt: str, choices: list[Any], sampling_seed: int,
            elapsed_seconds: float) -> dict[str, Any]:
    sample = output.outputs[0]
    raw = sample.text
    final_text = raw.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
    final_action = parse_action(final_text, choices) if "</think>" in raw else None
    ids = sample.token_ids
    reasoning_tokens = None
    if THINK_START_ID in ids and THINK_END_ID in ids:
        start = ids.index(THINK_START_ID)
        end = ids.index(THINK_END_ID, start + 1)
        reasoning_tokens = end - start - 1
    return {
        "prompt_sha256": digest(prompt),
        "sampling_seed": sampling_seed,
        "raw_output": raw,
        "final_text": final_text,
        "final_output": final_action,
        "valid": final_action is not None,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(ids),
        "reasoning_tokens": reasoning_tokens,
        "thinking_token_budget": BUDGET,
        "truncated": (sample.finish_reason == "length" or reasoning_tokens is None
                      or reasoning_tokens >= BUDGET),
        "batch_elapsed_seconds": round(elapsed_seconds, 3),
        "final_constraint": "complete_legal_action_choice",
    }


def inference_config(max_num_seqs: int, worker_count: int = 10) -> dict[str, Any]:
    return {
        "engine": "vllm", "thinking": True,
        "thinking_token_budget": BUDGET, "max_output_tokens": MAX_TOKENS,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "max_model_len": 12288, "gpu_memory_utilization": 0.95,
        "tensor_parallel_size": 1, "data_parallel_workers": worker_count,
        "max_num_seqs_per_worker": max_num_seqs,
        "sampler_backend": "pytorch_native (VLLM_USE_FLASHINFER_SAMPLER=0)",
        "structured_outputs_reasoning_parser": "qwen3",
        "final_constraint": "choice among all game-legal actions after thinking",
        "one_independent_request_per_decision": True,
        "automatic_retry": False,
        "g3_invalid_action_fallback": "first legal action; separately flagged",
    }


def sampling_params(model: str, game: str, case: str, step: str,
                    choices: list[Any], namespace: str = "independent") -> Any:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        seed=seed_for(model, game, case, step, namespace),
        thinking_token_budget=BUDGET, max_tokens=MAX_TOKENS,
        skip_special_tokens=False,
        structured_outputs=StructuredOutputsParams(
            choice=[action_text(action) for action in choices]),
    )


def infer_batch(llm: Any, model: str, game: str, case: str,
                requests: list[dict[str, Any]],
                namespace: str = "independent") -> list[dict[str, Any]]:
    params = [sampling_params(model, game, case, request["step"],
                             request["choices"], namespace)
              for request in requests]
    before = time.perf_counter()
    outputs = llm.chat(
        [[{"role": "user", "content": request["prompt"]}] for request in requests],
        sampling_params=params,
        chat_template_kwargs={"enable_thinking": True},
        use_tqdm=False,
    )
    batch_seconds = time.perf_counter() - before
    return [capture(output, request["prompt"], request["choices"], param.seed,
                    batch_seconds)
            for request, param, output in zip(requests, params, outputs, strict=True)]


def run_static_case(llm: Any, model: str, game: str, path: Path,
                    max_num_seqs: int,
                    namespace: str = "independent",
                    worker_count: int = 10) -> dict[str, Any]:
    question = read_json(path)
    case = question["case_id"]
    source = read_json(BENCHMARK / GAME_DIRS[game] / "game" /
                       f"{question['source_question_id']}.json")
    requests = []
    for turn in question["turns"]:
        choices = legal_actions(game, source, turn["source_round"] - 1)
        requests.append({"step": f"T{turn['turn']:02d}", "prompt": turn["prompt"],
                         "choices": choices})
    records = []
    for offset in range(0, len(requests), max_num_seqs):
        records.extend(infer_batch(llm, model, game, case,
                                   requests[offset:offset + max_num_seqs],
                                   namespace))
    for record, turn in zip(records, question["turns"], strict=True):
        record["turn"] = turn["turn"]
        record["source_round"] = turn["source_round"]
    return {
        "case_id": case, "task_id": question["task_id"],
        "source_question_id": question["source_question_id"],
        "condition": question["condition"], "model": model, "model_path": MODELS[model],
        "inference_config": inference_config(max_num_seqs, worker_count),
        "turns": records,
    }


def run_poker_case(llm: Any, model: str, path: Path,
                   max_num_seqs: int) -> dict[str, Any]:
    from poker_runtime import load_case, next_prompt

    case = path.stem
    question, answer, source = load_case("independent", case)
    hands = {number: {"hand": number, "decisions": [],
                      "terminal_public_history": None}
             for number in range(1, 21)}
    pending = []
    for number in hands:
        step = next_prompt(question, answer, source, number)
        assert not step["terminal"]
        pending.append({"hand": number, "decision_index": 1, "step": step})
    while pending:
        current, pending = pending[:max_num_seqs], pending[max_num_seqs:]
        requests = [
            {"step": f"H{job['hand']:02d}-D{job['decision_index']}",
             "prompt": job["step"]["prompt"],
             "choices": job["step"]["legal_actions"]}
            for job in current
        ]
        results = infer_batch(llm, model, "g3", case, requests)
        for job, record in zip(current, results, strict=True):
            step = job["step"]
            applied = record["final_output"]
            fallback = applied is None
            if fallback:
                applied = step["legal_actions"][0]
            record.update({
                "hand": job["hand"], "decision_index": job["decision_index"],
                "node": step["node"],
                "public_history_before": step["public_history"],
                "applied_action": applied,
                "fallback_used": fallback,
            })
            hands[job["hand"]]["decisions"].append(record)
            history = [*step["public_history"], applied]
            following = next_prompt(question, answer, source, job["hand"], history)
            if following["terminal"]:
                hands[job["hand"]]["terminal_public_history"] = following["public_history"]
            else:
                pending.append({"hand": job["hand"],
                                "decision_index": job["decision_index"] + 1,
                                "step": following})
    return {
        "case_id": case, "task_id": question["task_id"],
        "source_question_id": question["source_question_id"],
        "condition": "independent", "model": model, "model_path": MODELS[model],
        "inference_config": inference_config(max_num_seqs),
        "hands": [hands[number] for number in sorted(hands)],
    }


def output_path(game: str, model: str, case: str) -> Path:
    return OUTPUT / game / model / f"{case}.json"


def worker(gpu: int, model: str, cases: mp.Queue, results: mp.Queue,
           max_num_seqs: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    log_path = OUTPUT / "_logs" / model / f"gpu{gpu}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        begin = time.perf_counter()
        completed = 0
        try:
            from vllm import LLM
            from vllm.config import ReasoningConfig, StructuredOutputsConfig

            print(f"START {utc_now()} GPU={gpu} MODEL={model}", flush=True)
            llm = LLM(
                model=MODELS[model], tensor_parallel_size=1, dtype="bfloat16",
                max_model_len=12288, max_num_seqs=max_num_seqs,
                gpu_memory_utilization=0.95,
                reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
                structured_outputs_config=StructuredOutputsConfig(reasoning_parser="qwen3"),
                seed=20261011,
                **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
            )
            print(f"READY {utc_now()} GPU={gpu} load_seconds={time.perf_counter()-begin:.2f}", flush=True)
            while True:
                item = cases.get()
                if item is None:
                    break
                game, case = item
                path = ROOT / "question" / game / f"{case}.json"
                start = time.perf_counter()
                if game == "g3":
                    data = run_poker_case(llm, model, path, max_num_seqs)
                else:
                    data = run_static_case(llm, model, game, path, max_num_seqs)
                data["case_elapsed_seconds"] = round(time.perf_counter() - start, 3)
                data["completed_at_utc"] = utc_now()
                save_json(output_path(game, model, case), data)
                completed += 1
                print(f"DONE {utc_now()} GPU={gpu} {game} {case} seconds={data['case_elapsed_seconds']}", flush=True)
            results.put({"gpu": gpu, "completed_cases": completed,
                         "worker_elapsed_seconds": round(time.perf_counter()-begin, 3),
                         "status": "complete"})
            print(f"STOP {utc_now()} GPU={gpu} cases={completed}", flush=True)
        except BaseException:
            error = traceback.format_exc()
            print(error, flush=True)
            results.put({"gpu": gpu, "completed_cases": completed,
                         "worker_elapsed_seconds": round(time.perf_counter()-begin, 3),
                         "status": "error", "error": error})
            raise


def all_cases() -> list[tuple[str, str]]:
    cases = []
    for game in GAME_DIRS:
        for path in sorted((ROOT / "question" / game).glob("*.json")):
            cases.append((game, path.stem))
    expected = {"g1": 60, "g2": 6, "g3": 120, "g4": 60,
                "g5": 60, "g6": 60, "g7": 11, "g8": 11}
    actual = {game: sum(c[0] == game for c in cases) for game in GAME_DIRS}
    if actual != expected:
        raise ValueError(f"Unexpected question coverage: {actual}")
    priority = {"g3": 0, "g4": 1, "g6": 2, "g5": 3,
                "g1": 4, "g7": 5, "g8": 6, "g2": 7}
    return sorted(cases, key=lambda c: (priority[c[0]], c[1]))


def valid_completed_path(game: str, model: str, case: str) -> bool:
    path = output_path(game, model, case)
    if not path.exists():
        return False
    data = read_json(path)
    if data.get("case_id") != case or data.get("model") != model:
        raise ValueError(f"Stale output: {path}")
    if game == "g3":
        return len(data.get("hands", [])) == 20 and all(
            hand.get("terminal_public_history") is not None for hand in data["hands"])
    expected = 15 if game == "g4" else 10
    return len(data.get("turns", [])) == expected


def run_model(model: str, gpu_ids: list[int], max_num_seqs: int) -> None:
    ordered = all_cases()
    pending = [(game, case) for game, case in ordered
               if not valid_completed_path(game, model, case)]
    start_utc = utc_now()
    start = time.perf_counter()
    print(f"MODEL_START {start_utc} model={model} pending={len(pending)} gpus={gpu_ids}", flush=True)
    if not pending:
        print(f"MODEL_ALREADY_COMPLETE model={model}", flush=True)
        return
    ctx = mp.get_context("spawn")
    case_queue = ctx.Queue()
    result_queue = ctx.Queue()
    for item in pending:
        case_queue.put(item)
    for _ in gpu_ids:
        case_queue.put(None)
    processes = [ctx.Process(target=worker, args=(gpu, model, case_queue,
                                                   result_queue, max_num_seqs))
                 for gpu in gpu_ids]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    worker_results = []
    for _ in processes:
        try:
            worker_results.append(result_queue.get(timeout=10))
        except queue.Empty:
            break
    coverage = {game: sum(valid_completed_path(g, model, c)
                          for g, c in ordered if g == game)
                for game in GAME_DIRS}
    elapsed = time.perf_counter() - start
    report = {
        "model": model, "model_path": MODELS[model],
        "started_at_utc": start_utc, "finished_at_utc": utc_now(),
        "elapsed_seconds": round(elapsed, 3),
        "gpu_ids": gpu_ids, "max_num_seqs_per_worker": max_num_seqs,
        "pending_cases_at_start": len(pending),
        "coverage_by_game": coverage,
        "expected_cases": len(ordered),
        "completed_cases": sum(coverage.values()),
        "workers": sorted(worker_results, key=lambda r: r["gpu"]),
        "worker_exit_codes": {str(gpu): p.exitcode for gpu, p in zip(gpu_ids, processes)},
    }
    save_json(OUTPUT / "_runs" / f"{model}.json", report)
    print(f"MODEL_END {report['finished_at_utc']} model={model} elapsed={elapsed:.1f}s coverage={coverage}", flush=True)
    if any(p.exitcode != 0 for p in processes) or report["completed_cases"] != len(ordered):
        raise RuntimeError(f"Incomplete run for {model}; inspect {OUTPUT / '_logs' / model}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MODELS),
                        default=list(MODELS))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--max-num-seqs", type=int, default=24)
    args = parser.parse_args()
    gpu_ids = [int(value) for value in args.gpus.split(",")]
    if len(gpu_ids) != len(set(gpu_ids)) or not gpu_ids:
        raise ValueError("GPU IDs must be distinct and nonempty")
    for model in args.models:
        run_model(model, gpu_ids, args.max_num_seqs)


if __name__ == "__main__":
    main()
