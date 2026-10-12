"""Run Task 2 strategy-execution questions with Qwen3 models.

From the repository root:
    conda run -n scm python tasks/2_execute/run.py --check-only
    conda run -n scm python tasks/2_execute/run.py --smoke
    conda run --no-capture-output -n scm python tasks/2_execute/run.py

Full runs use ten GPUs by default, one vLLM model instance per GPU. Every
turn is a separate chat request; turns are batched only for throughput. The
Gold answer files are checked for input consistency before inference, but
never used to constrain or score model outputs.
All generated artifacts are written below tasks/2_execute/output/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
BENCHMARK = PROJECT / "benchmark"
OUTPUT = ROOT / "output"
MODELS = {
    "qwen3-4b": "/data/scm25/model/Qwen/Qwen3-4B",
    "qwen3-14b": "/data/scm25/model/Qwen/Qwen3-14B",
    "qwen3-30b-a3b": "/data/scm25/model/Qwen/Qwen3-30B-A3B",
    "qwen3-8b": "/data/scm25/model/Qwen/Qwen3-8B",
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
CASE_COUNTS = {"g1": 150, "g2": 15, "g3": 300, "g4": 150,
               "g5": 150, "g6": 150, "g7": 15, "g8": 15}
TURN_COUNTS = {"g1": 1500, "g2": 150, "g3": 4661, "g4": 2250,
               "g5": 1500, "g6": 1500, "g7": 150, "g8": 150}
PRIORITY = {"g3": 8, "g4": 1, "g6": 2, "g5": 3,
            "g1": 4, "g7": 5, "g8": 6, "g2": 7}
POKER_LEGAL = {"start": ["check", "bet"],
               "check": ["check", "bet"],
               "bet": ["fold", "call"],
               "check_bet": ["fold", "call"]}
THINK_START_ID = 151667
THINK_END_ID = 151668
BUDGET = 8192
MAX_TOKENS = BUDGET + 128


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def duration(seconds: float) -> str:
    whole = max(0, int(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def action_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":")) if isinstance(value, list) else str(value)


def allocations(total: int, count: int) -> list[list[int]]:
    if count == 1:
        return [[total]]
    return [[first, *rest] for first in range(total + 1)
            for rest in allocations(total - first, count - 1)]


def legal_actions(game: str, source: dict[str, Any] | None,
                  turn: dict[str, Any]) -> list[Any]:
    if game == "g3":
        return POKER_LEGAL[turn["target_node"]]
    assert source is not None
    row = source["rounds"][turn["source_round"] - 1]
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


def source_game(game: str, question: dict[str, Any]) -> dict[str, Any] | None:
    if game == "g3":
        return None
    path = BENCHMARK / GAME_DIRS[game] / "game" / f"{question['source_question_id']}.json"
    source = read_json(path)
    if source["question_id"] != question["source_question_id"]:
        raise ValueError(f"Source game mismatch: {path}")
    return source


def ordered_cases() -> list[tuple[str, str]]:
    cases = []
    for game, count in CASE_COUNTS.items():
        paths = sorted((ROOT / "question" / game).glob("*.json"))
        if len(paths) != count:
            raise ValueError(f"Expected {count} {game} cases, found {len(paths)}")
        cases.extend((game, path.stem) for path in paths)
    return sorted(cases, key=lambda item: (PRIORITY[item[0]], item[1]))


def check_inputs() -> dict[str, dict[str, int]]:
    coverage = {}
    for game, expected_cases in CASE_COUNTS.items():
        questions = sorted((ROOT / "question" / game).glob("*.json"))
        answers = sorted((ROOT / "answer" / game).glob("*.json"))
        if (len(questions) != expected_cases
                or {p.name for p in questions} != {p.name for p in answers}):
            raise ValueError(f"Incomplete {game} question/answer pairs")
        prompts = 0
        pairs = set()
        for path in questions:
            question = read_json(path)
            answer = read_json(ROOT / "answer" / game / path.name)
            for key in ("case_id", "task_id", "source_question_id",
                        "source_player", "target_player", "source_level", "target_level"):
                if question[key] != answer[key]:
                    raise ValueError(f"{game}/{path.name}: {key} mismatch")
            if (question["case_id"] != path.stem
                    or question["target_player"] != "player_1"
                    or not 0 <= question["source_level"] < question["target_level"] <= 5
                    or len(question["turns"]) != len(answer["turns"])):
                raise ValueError(f"Invalid case metadata: {path}")
            pairs.add((question["source_level"], question["target_level"]))
            source = source_game(game, question)
            for qturn, aturn in zip(question["turns"], answer["turns"], strict=True):
                if qturn["turn"] != aturn["turn"] or not qturn["prompt"]:
                    raise ValueError(f"Turn mismatch: {path}")
                if game == "g3":
                    if (qturn["source_hand"] != aturn["source_hand"]
                            or qturn["mode"] != "immediate_response"
                            or qturn["target_player"] != "player_1"):
                        raise ValueError(f"Poker turn mismatch: {path}")
                elif qturn["source_round"] != aturn["source_round"]:
                    raise ValueError(f"Round mismatch: {path}")
                choices = legal_actions(game, source, qturn)
                allowed = {action_text(action) for action in choices}
                accepted = {action_text(action) for action in aturn["accepted_actions"]}
                if not choices or not accepted or not accepted <= allowed:
                    raise ValueError(f"Invalid legal/accepted actions: {path}")
                regex = re.compile(qturn["final_regex"])
                if not all(regex.fullmatch(value) for value in allowed):
                    raise ValueError(f"Regex excludes a legal action: {path}")
                prompts += 1
        if len(pairs) != 15 or prompts != TURN_COUNTS[game]:
            raise ValueError(f"Coverage mismatch for {game}: {len(pairs)} pairs, {prompts} turns")
        coverage[game] = {"cases": len(questions), "prompts": prompts}
    return coverage


def question_path(game: str, case: str) -> Path:
    return ROOT / "question" / game / f"{case}.json"


def output_path(game: str, model: str, case: str) -> Path:
    return OUTPUT / game / model / f"{case}.json"


def case_requests(game: str, case: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    question = read_json(question_path(game, case))
    source = source_game(game, question)
    requests = []
    for turn in question["turns"]:
        choices = legal_actions(game, source, turn)
        requests.append({
            "game": game, "case": case, "turn": turn["turn"],
            "prompt": turn["prompt"], "choices": choices,
            "metadata": {key: turn[key] for key in turn if key not in
                         {"prompt", "final_regex"}},
        })
    return question, requests


def seed_for(request: dict[str, Any], model: str, attempt: int) -> int:
    key = (f"execute-v1:{model}:{request['game']}:{request['case']}:"
           f"T{request['turn']:03d}:A{attempt}")
    return int(digest(key)[:8], 16)


def sample_params(request: dict[str, Any], model: str, attempt: int) -> Any:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        seed=seed_for(request, model, attempt),
        thinking_token_budget=BUDGET, max_tokens=MAX_TOKENS,
        skip_special_tokens=False,
        structured_outputs=StructuredOutputsParams(
            choice=[action_text(action) for action in request["choices"]]),
    )


def capture(output: Any, request: dict[str, Any], seed: int,
            batch_seconds: float) -> dict[str, Any]:
    sample = output.outputs[0]
    raw = sample.text
    final_text = raw.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()
    final_action = None
    if "</think>" in raw:
        for action in request["choices"]:
            if final_text == action_text(action):
                final_action = action
                break
    ids = sample.token_ids
    reasoning_tokens = None
    if THINK_START_ID in ids and THINK_END_ID in ids:
        start = ids.index(THINK_START_ID)
        end = ids.index(THINK_END_ID, start + 1)
        reasoning_tokens = end - start - 1
    return {
        "prompt_sha256": digest(request["prompt"]),
        "sampling_seed": seed,
        "raw_output": raw, "final_text": final_text,
        "final_output": final_action, "valid": final_action is not None,
        "finish_reason": sample.finish_reason,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_tokens": len(ids),
        "reasoning_tokens": reasoning_tokens,
        "thinking_token_budget": BUDGET,
        "truncated": (sample.finish_reason == "length" or reasoning_tokens is None
                      or reasoning_tokens >= BUDGET),
        "batch_elapsed_seconds": round(batch_seconds, 3),
        "final_constraint": "complete_legal_action_choice",
    }


def infer_batch(llm: Any, model: str, requests: list[dict[str, Any]],
                max_attempts: int = 2) -> list[dict[str, Any]]:
    records: list[dict[str, Any] | None] = [None] * len(requests)
    previous: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(requests))}
    pending = list(range(len(requests)))
    for attempt in range(1, max_attempts + 1):
        if not pending:
            break
        current = pending
        pending = []
        params = [sample_params(requests[i], model, attempt) for i in current]
        start = time.perf_counter()
        outputs = llm.chat(
            [[{"role": "user", "content": requests[i]["prompt"]}] for i in current],
            sampling_params=params,
            chat_template_kwargs={"enable_thinking": True},
            use_tqdm=False,
        )
        batch_seconds = time.perf_counter() - start
        for i, param, output in zip(current, params, outputs, strict=True):
            record = capture(output, requests[i], param.seed, batch_seconds)
            if record["valid"]:
                record["attempt_count"] = attempt
                record["previous_attempts"] = previous[i]
                record.update(requests[i]["metadata"])
                records[i] = record
            else:
                previous[i].append(record)
                pending.append(i)
    if pending:
        examples = [(requests[i]["game"], requests[i]["case"], requests[i]["turn"])
                    for i in pending[:5]]
        raise RuntimeError(f"No legal model action after {max_attempts} attempts: {examples}")
    if any(record is None for record in records):
        raise RuntimeError("Missing inference record")
    return records


def config(max_num_seqs: int, worker_count: int, max_attempts: int) -> dict[str, Any]:
    return {
        "engine": "vllm", "thinking": True,
        "thinking_token_budget": BUDGET, "max_output_tokens": MAX_TOKENS,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "max_model_len": 12288, "gpu_memory_utilization": 0.95,
        "tensor_parallel_size": 1, "data_parallel_workers": worker_count,
        "max_num_seqs_per_worker": max_num_seqs,
        "sampler_backend": "pytorch_native (VLLM_USE_FLASHINFER_SAMPLER=0)",
        "structured_outputs_reasoning_parser": "qwen3",
        "final_constraint": "all game-legal actions after thinking",
        "max_attempts_on_invalid_output": max_attempts,
        "one_independent_request_per_turn": True,
    }


def complete_output(game: str, model: str, case: str) -> bool:
    path = output_path(game, model, case)
    if not path.exists():
        return False
    question, requests = case_requests(game, case)
    result = read_json(path)
    if (result.get("case_id") != case or result.get("model") != model
            or result.get("source_level") != question["source_level"]
            or result.get("target_level") != question["target_level"]):
        raise ValueError(f"Stale output: {path}")
    if len(result.get("turns", [])) != len(question["turns"]):
        return False
    for request, record in zip(requests, result["turns"], strict=True):
        allowed = {action_text(action) for action in request["choices"]}
        if (record.get("turn") != request["turn"]
                or record.get("prompt_sha256") != digest(request["prompt"])
                or not record.get("valid")
                or record.get("final_text") not in allowed
                or action_text(record.get("final_output")) != record.get("final_text")
                or "</think>" not in record.get("raw_output", "")):
            return False
    return True


def run_case(llm: Any, model: str, game: str, case: str,
             max_num_seqs: int, worker_count: int,
             max_attempts: int) -> dict[str, Any]:
    question, requests = case_requests(game, case)
    records = []
    for offset in range(0, len(requests), max_num_seqs):
        records.extend(infer_batch(llm, model, requests[offset:offset + max_num_seqs],
                                   max_attempts))
    return {
        "case_id": case, "task_id": question["task_id"],
        "source_question_id": question["source_question_id"],
        "source_player": question["source_player"],
        "target_player": question["target_player"],
        "source_level": question["source_level"],
        "target_level": question["target_level"],
        "model": model, "model_path": MODELS[model],
        "inference_config": config(max_num_seqs, worker_count, max_attempts),
        "turns": records,
    }


def make_llm(model: str, max_num_seqs: int) -> Any:
    from vllm import LLM
    from vllm.config import ReasoningConfig, StructuredOutputsConfig

    return LLM(
        model=MODELS[model], tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=12288, max_num_seqs=max_num_seqs,
        gpu_memory_utilization=0.95,
        reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
        structured_outputs_config=StructuredOutputsConfig(reasoning_parser="qwen3"),
        seed=20261011,
        **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
    )


def worker(gpu: int, model: str, cases: mp.Queue, results: mp.Queue,
           max_num_seqs: int, worker_count: int, max_attempts: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    log_path = OUTPUT / "_logs" / model / f"gpu{gpu}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        start = time.perf_counter()
        completed = 0
        try:
            print(f"START {utc_now()} gpu={gpu} model={model}", flush=True)
            llm = make_llm(model, max_num_seqs)
            print(f"READY {utc_now()} gpu={gpu} load_seconds={time.perf_counter()-start:.2f}", flush=True)
            while True:
                item = cases.get()
                if item is None:
                    break
                game, case = item
                before = time.perf_counter()
                value = run_case(llm, model, game, case, max_num_seqs,
                                 worker_count, max_attempts)
                value["case_elapsed_seconds"] = round(time.perf_counter()-before, 3)
                value["completed_at_utc"] = utc_now()
                save_json(output_path(game, model, case), value)
                completed += 1
                results.put({"event": "case", "gpu": gpu, "game": game,
                             "case": case, "turns": len(value["turns"])})
                print(f"DONE {utc_now()} gpu={gpu} {game} {case} "
                      f"seconds={value['case_elapsed_seconds']}", flush=True)
            results.put({"event": "worker", "gpu": gpu, "completed_cases": completed,
                         "worker_elapsed_seconds": round(time.perf_counter()-start, 3),
                         "status": "complete"})
            print(f"STOP {utc_now()} gpu={gpu} cases={completed}", flush=True)
        except BaseException:
            error = traceback.format_exc()
            print(error, flush=True)
            results.put({"event": "worker", "gpu": gpu, "completed_cases": completed,
                         "worker_elapsed_seconds": round(time.perf_counter()-start, 3),
                         "status": "error", "error": error})
            raise


def run_full_model(model: str, gpu_ids: list[int], max_num_seqs: int,
                   max_attempts: int) -> None:
    cases = ordered_cases()
    pending = [(game, case) for game, case in cases
               if not complete_output(game, model, case)]
    pending_prompts = sum(len(read_json(question_path(game, case))["turns"])
                          for game, case in pending)
    total_prompts = sum(TURN_COUNTS.values())
    started_at = utc_now()
    start = time.perf_counter()
    print(f"MODEL_START {started_at} model={model} pending={len(pending)} gpus={gpu_ids}", flush=True)
    if not pending:
        print(f"MODEL_ALREADY_COMPLETE model={model}", flush=True)
        return
    context = mp.get_context("spawn")
    case_queue = context.Queue()
    result_queue = context.Queue()
    for item in pending:
        case_queue.put(item)
    for _ in gpu_ids:
        case_queue.put(None)
    processes = [context.Process(
        target=worker,
        args=(gpu, model, case_queue, result_queue,
              max_num_seqs, len(gpu_ids), max_attempts),
    ) for gpu in gpu_ids]
    for process in processes:
        process.start()
    worker_results = []
    completed_new_cases = 0
    completed_new_prompts = 0
    last_progress_at = start
    last_reported_cases = -1

    def record_event(event: dict[str, Any]) -> None:
        nonlocal completed_new_cases, completed_new_prompts
        if event["event"] == "case":
            completed_new_cases += 1
            completed_new_prompts += event["turns"]
        elif event["event"] == "worker":
            worker_results.append({key: value for key, value in event.items()
                                   if key != "event"})
        else:
            raise ValueError(f"Unknown worker event: {event}")

    while True:
        try:
            record_event(result_queue.get(timeout=5))
        except queue.Empty:
            pass
        now = time.perf_counter()
        if (completed_new_cases != last_reported_cases
                and (completed_new_cases == len(pending)
                     or completed_new_cases > 0 and completed_new_cases % 10 == 0)
                or now - last_progress_at >= 30):
            elapsed = now - start
            eta = (duration(elapsed * (pending_prompts - completed_new_prompts)
                            / completed_new_prompts)
                   if completed_new_prompts else "--:--:--")
            total_done_cases = len(cases) - len(pending) + completed_new_cases
            total_done_prompts = total_prompts - pending_prompts + completed_new_prompts
            print(f"PROGRESS model={model} cases={total_done_cases}/{len(cases)} "
                  f"prompts={total_done_prompts}/{total_prompts} "
                  f"({100 * total_done_prompts / total_prompts:.1f}%) "
                  f"elapsed={duration(elapsed)} eta_rough={eta}", flush=True)
            last_progress_at = now
            last_reported_cases = completed_new_cases
        if not any(process.is_alive() for process in processes):
            for process in processes:
                process.join()
            while True:
                try:
                    record_event(result_queue.get_nowait())
                except queue.Empty:
                    break
            break
    coverage = {game: sum(complete_output(g, model, case)
                          for g, case in cases if g == game)
                for game in CASE_COUNTS}
    report = {
        "model": model, "model_path": MODELS[model],
        "started_at_utc": started_at, "finished_at_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter()-start, 3),
        "gpu_ids": gpu_ids, "max_num_seqs_per_worker": max_num_seqs,
        "pending_cases_at_start": len(pending),
        "coverage_by_game": coverage,
        "expected_cases": len(cases),
        "completed_cases": sum(coverage.values()),
        "workers": sorted(worker_results, key=lambda row: row["gpu"]),
        "worker_exit_codes": {str(gpu): process.exitcode
                              for gpu, process in zip(gpu_ids, processes)},
    }
    destination = OUTPUT / "_runs" / f"{model}.json"
    save_json(destination, report)
    print(f"MODEL_END {report['finished_at_utc']} model={model} "
          f"elapsed={report['elapsed_seconds']:.1f}s coverage={coverage}", flush=True)
    if (any(process.exitcode != 0 for process in processes)
            or report["completed_cases"] != len(cases)):
        raise RuntimeError(f"Incomplete {model} run; inspect {destination}")


def smoke_requests(per_game: int) -> list[dict[str, Any]]:
    jobs = []
    for game, count in CASE_COUNTS.items():
        paths = sorted((ROOT / "question" / game).glob("*.json"))
        if len(paths) != count or per_game > len(paths):
            raise ValueError(f"Cannot sample {per_game} cases from {game}")
        for i in range(per_game):
            position = round(i * (len(paths) - 1) / (per_game - 1)) if per_game > 1 else 0
            case = paths[position].stem
            _, requests = case_requests(game, case)
            turn_position = round(i * (len(requests) - 1) / (per_game - 1)) if per_game > 1 else 0
            jobs.append(requests[turn_position])
    return jobs


def run_smoke_model(model: str, gpu: int, max_num_seqs: int,
                    max_attempts: int, per_game: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    jobs = smoke_requests(per_game)
    started_at = utc_now()
    start = time.perf_counter()
    print(f"SMOKE_START {started_at} model={model} gpu={gpu} prompts={len(jobs)}", flush=True)
    llm = make_llm(model, max_num_seqs)
    records = []
    for offset in range(0, len(jobs), max_num_seqs):
        batch = jobs[offset:offset + max_num_seqs]
        records.extend(infer_batch(llm, model, batch, max_attempts))
    by_game = {game: {"prompts": 0, "valid": 0,
                      "budget_hits": 0, "retried": 0}
               for game in CASE_COUNTS}
    for request, record in zip(jobs, records, strict=True):
        game = request["game"]
        case = request["case"]
        turn = request["turn"]
        item = {"game": game, "case_id": case, "model": model,
                "prompt_sha256": digest(request["prompt"]),
                "legal_action_count": len(request["choices"]),
                "turn": turn, "record": record}
        destination = OUTPUT / "_smoke" / game / model / f"{case}-T{turn:03d}.json"
        save_json(destination, item)
        stats = by_game[game]
        stats["prompts"] += 1
        stats["valid"] += record["valid"]
        stats["budget_hits"] += record["truncated"]
        stats["retried"] += record["attempt_count"] > 1
        print(f"SMOKE_RESULT model={model} {game} {case} T{turn} "
              f"action={action_text(record['final_output'])} "
              f"valid={record['valid']} attempts={record['attempt_count']}", flush=True)
    report = {
        "model": model, "model_path": MODELS[model],
        "gpu": gpu, "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter()-start, 3),
        "config": config(max_num_seqs, 1, max_attempts),
        "by_game": by_game,
        "total_prompts": len(jobs),
        "valid_prompts": sum(row["valid"] for row in by_game.values()),
    }
    save_json(OUTPUT / "_smoke" / "_runs" / f"{model}.json", report)
    print(f"SMOKE_END {report['finished_at_utc']} model={model} "
          f"elapsed={report['elapsed_seconds']:.1f}s valid={report['valid_prompts']}/{len(jobs)}", flush=True)


def smoke_worker(model: str, gpu: int, max_num_seqs: int,
                 max_attempts: int, per_game: int) -> None:
    log_path = OUTPUT / "_smoke" / "_logs" / f"{model}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        try:
            run_smoke_model(model, gpu, max_num_seqs, max_attempts, per_game)
        except BaseException:
            print(traceback.format_exc(), flush=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MODELS),
                        default=list(MODELS), help="Default: all four models")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--max-num-seqs", type=int, default=24)
    parser.add_argument("--max-attempts", type=int, default=2,
                        help="Retry an invalid final action with a fresh thinking request")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="Use only the first GPU and sample a few prompts from each game")
    parser.add_argument("--smoke-per-game", type=int, default=3)
    args = parser.parse_args()
    if args.max_num_seqs < 1 or args.max_attempts < 1 or args.smoke_per_game < 1:
        parser.error("Sequence, attempt, and smoke counts must be positive")
    gpu_ids = [int(text) for text in args.gpus.split(",")]
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)) or any(gpu < 0 for gpu in gpu_ids):
        parser.error("--gpus must contain distinct nonnegative GPU IDs")
    coverage = check_inputs()
    print(f"INPUT_OK cases={sum(row['cases'] for row in coverage.values())} "
          f"prompts={sum(row['prompts'] for row in coverage.values())} "
          f"by_game={coverage}", flush=True)
    if args.check_only:
        return
    for model in args.models:
        if args.smoke:
            process = mp.get_context("spawn").Process(
                target=smoke_worker,
                args=(model, gpu_ids[0], args.max_num_seqs,
                      args.max_attempts, args.smoke_per_game),
            )
            print(f"SMOKE_START model={model} gpu={gpu_ids[0]} "
                  f"log={OUTPUT / '_smoke' / '_logs' / f'{model}.log'}", flush=True)
            process.start()
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"Smoke test failed for {model}; see "
                                   f"{OUTPUT / '_smoke' / '_logs' / f'{model}.log'}")
            report = read_json(OUTPUT / "_smoke" / "_runs" / f"{model}.json")
            print(f"SMOKE_END model={model} "
                  f"valid={report['valid_prompts']}/{report['total_prompts']} "
                  f"elapsed={report['elapsed_seconds']}s", flush=True)
        else:
            run_full_model(model, gpu_ids, args.max_num_seqs, args.max_attempts)


if __name__ == "__main__":
    main()
