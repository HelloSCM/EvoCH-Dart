"""Run the level0–level4 direct-play baseline on Qwen3 models.

Examples:
    conda run -n scm python tasks/3_baseline/run_level.py --level 2
    conda run -n scm python tasks/3_baseline/run_level.py --level 0 --models qwen3-4b
    python tasks/3_baseline/run_level.py --level 4 --check-only

Each level uses its own question/ and answer/ inputs. All generated files go
under that level's output/ directory. Complete case files are skipped on rerun.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import run_independent as common


EXPECTED = {"g1": 10, "g2": 1, "g3": 20, "g4": 10,
            "g5": 10, "g6": 10, "g7": 1, "g8": 1}
PRIORITY = {"g3": 0, "g4": 1, "g6": 2, "g5": 3,
            "g1": 4, "g7": 5, "g8": 6, "g2": 7}


def level_root(level: int) -> Path:
    if level not in range(5):
        raise ValueError("level must be 0, 1, 2, 3, or 4")
    return HERE / f"level{level}"


def output_path(level: int, game: str, model: str, case: str) -> Path:
    return level_root(level) / "output" / game / model / f"{case}.json"


def cases_for(level: int) -> list[tuple[str, str]]:
    root = level_root(level)
    cases = []
    for game, count in EXPECTED.items():
        questions = sorted((root / "question" / game).glob("*.json"))
        answers = sorted((root / "answer" / game).glob("*.json"))
        if len(questions) != count or {p.name for p in questions} != {p.name for p in answers}:
            raise ValueError(f"Incomplete {game} question/answer pair for level{level}")
        cases.extend((game, path.stem) for path in questions)
    return sorted(cases, key=lambda item: (PRIORITY[item[0]], item[1]))


def completed_output(level: int, game: str, model: str, case: str) -> bool:
    path = output_path(level, game, model, case)
    if not path.exists():
        return False
    data = common.read_json(path)
    if (data.get("case_id") != case or data.get("model") != model
            or data.get("condition") != "with_history"):
        raise ValueError(f"Stale output: {path}")
    if game == "g3":
        return (len(data.get("hands", [])) == 20
                and all(hand.get("terminal_public_history") is not None
                        for hand in data["hands"]))
    return len(data.get("turns", [])) == (15 if game == "g4" else 10)


def run_poker_case(llm: Any, level: int, model: str, case: str,
                   max_num_seqs: int, worker_count: int) -> dict[str, Any]:
    from poker_runtime import load_case, next_prompt

    folder = f"level{level}"
    question, answer, source = load_case(folder, case)
    completed_histories: list[list[str]] = []
    hands = []
    for hand_number in range(1, 21):
        history: list[str] = []
        decisions = []
        while True:
            step = next_prompt(
                question, answer, source, hand_number, history,
                completed_histories=completed_histories,
            )
            if step["terminal"]:
                history = step["public_history"]
                break
            index = len(decisions) + 1
            request = {
                "step": f"H{hand_number:02d}-D{index}",
                "prompt": step["prompt"],
                "choices": step["legal_actions"],
            }
            record = common.infer_batch(
                llm, model, "g3", case, [request], namespace=folder,
            )[0]
            action = record["final_output"]
            fallback = action is None
            if fallback:
                action = step["legal_actions"][0]
            record.update({
                "hand": hand_number, "decision_index": index,
                "node": step["node"],
                "public_history_before": step["public_history"],
                "applied_action": action, "fallback_used": fallback,
            })
            decisions.append(record)
            history = [*step["public_history"], action]
        completed_histories.append(history)
        hands.append({"hand": hand_number, "decisions": decisions,
                      "terminal_public_history": history})
    config = common.inference_config(max_num_seqs, worker_count)
    config["history_condition"] = "with_history"
    config["g3_hand_order"] = "sequential_with_prior_visible_hands"
    return {
        "case_id": case, "task_id": question["task_id"],
        "source_question_id": question["source_question_id"],
        "condition": "with_history", "level": level,
        "model": model, "model_path": common.MODELS[model],
        "inference_config": config, "hands": hands,
    }


def worker(level: int, gpu: int, model: str, cases: mp.Queue,
           results: mp.Queue, max_num_seqs: int, worker_count: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    log_path = level_root(level) / "output" / "_logs" / model / f"gpu{gpu}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        start = time.perf_counter()
        count = 0
        try:
            from vllm import LLM
            from vllm.config import ReasoningConfig, StructuredOutputsConfig

            print(f"START {common.utc_now()} level={level} gpu={gpu} model={model}", flush=True)
            llm = LLM(
                model=common.MODELS[model], tensor_parallel_size=1,
                dtype="bfloat16", max_model_len=12288,
                max_num_seqs=max_num_seqs, gpu_memory_utilization=0.95,
                reasoning_config=ReasoningConfig(reasoning_parser="qwen3"),
                structured_outputs_config=StructuredOutputsConfig(reasoning_parser="qwen3"),
                seed=20261011,
                **({"moe_backend": "triton"} if model == "qwen3-30b-a3b" else {}),
            )
            print(f"READY {common.utc_now()} gpu={gpu} load_seconds={time.perf_counter()-start:.2f}", flush=True)
            while True:
                item = cases.get()
                if item is None:
                    break
                game, case = item
                before = time.perf_counter()
                if game == "g3":
                    data = run_poker_case(llm, level, model, case,
                                          max_num_seqs, worker_count)
                else:
                    path = level_root(level) / "question" / game / f"{case}.json"
                    data = common.run_static_case(
                        llm, model, game, path, max_num_seqs,
                        namespace=f"level{level}", worker_count=worker_count,
                    )
                    data["level"] = level
                    data["inference_config"]["history_condition"] = "with_history"
                data["case_elapsed_seconds"] = round(time.perf_counter()-before, 3)
                data["completed_at_utc"] = common.utc_now()
                common.save_json(output_path(level, game, model, case), data)
                count += 1
                print(f"DONE {common.utc_now()} gpu={gpu} {game} {case} seconds={data['case_elapsed_seconds']}", flush=True)
            results.put({"gpu": gpu, "completed_cases": count,
                         "worker_elapsed_seconds": round(time.perf_counter()-start, 3),
                         "status": "complete"})
            print(f"STOP {common.utc_now()} gpu={gpu} cases={count}", flush=True)
        except BaseException:
            error = traceback.format_exc()
            print(error, flush=True)
            results.put({"gpu": gpu, "completed_cases": count,
                         "worker_elapsed_seconds": round(time.perf_counter()-start, 3),
                         "status": "error", "error": error})
            raise


def run_model(level: int, model: str, gpu_ids: list[int], max_num_seqs: int) -> None:
    ordered = cases_for(level)
    pending = [(game, case) for game, case in ordered
               if not completed_output(level, game, model, case)]
    started_at = common.utc_now()
    start = time.perf_counter()
    print(f"MODEL_START {started_at} level={level} model={model} pending={len(pending)} gpus={gpu_ids}", flush=True)
    if not pending:
        print(f"MODEL_ALREADY_COMPLETE level={level} model={model}", flush=True)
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
        args=(level, gpu, model, case_queue, result_queue,
              max_num_seqs, len(gpu_ids)),
    ) for gpu in gpu_ids]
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
    coverage = {game: sum(completed_output(level, g, model, c)
                          for g, c in ordered if g == game)
                for game in EXPECTED}
    report = {
        "level": level, "condition": "with_history",
        "model": model, "model_path": common.MODELS[model],
        "started_at_utc": started_at,
        "finished_at_utc": common.utc_now(),
        "elapsed_seconds": round(time.perf_counter()-start, 3),
        "gpu_ids": gpu_ids, "max_num_seqs_per_worker": max_num_seqs,
        "pending_cases_at_start": len(pending),
        "coverage_by_game": coverage,
        "expected_cases": len(ordered),
        "completed_cases": sum(coverage.values()),
        "workers": sorted(worker_results, key=lambda item: item["gpu"]),
        "worker_exit_codes": {str(gpu): process.exitcode
                              for gpu, process in zip(gpu_ids, processes)},
    }
    destination = level_root(level) / "output" / "_runs" / f"{model}.json"
    common.save_json(destination, report)
    print(f"MODEL_END {report['finished_at_utc']} level={level} model={model} "
          f"elapsed={report['elapsed_seconds']:.1f}s coverage={coverage}", flush=True)
    if any(process.exitcode != 0 for process in processes) or report["completed_cases"] != len(ordered):
        raise RuntimeError(f"Incomplete {model} level{level} run; see {destination}")


def check_only(level: int) -> None:
    from poker_runtime import load_case, next_prompt

    root = level_root(level)
    counts = {}
    for game, case in cases_for(level):
        question = common.read_json(root / "question" / game / f"{case}.json")
        answer = common.read_json(root / "answer" / game / f"{case}.json")
        for key in ("case_id", "task_id", "source_question_id", "condition"):
            if question[key] != answer[key]:
                raise ValueError(f"{game}/{case}: {key} mismatch")
        if question["condition"] != "with_history":
            raise ValueError(f"{game}/{case}: wrong condition")
        if game == "g3":
            q, a, source = load_case(f"level{level}", case)
            if len(q["hands"]) != 20 or len(a["hands"]) != 20:
                raise ValueError(f"{game}/{case}: wrong hand count")
            # Later prompts depend on earlier model moves and are checked
            # during live inference.
            step = next_prompt(q, a, source, 1)
            if step["terminal"] or not step["prompt"]:
                raise ValueError(f"{game}/{case}: missing first prompt")
        else:
            source = common.read_json(
                common.BENCHMARK / common.GAME_DIRS[game] / "game" /
                f"{question['source_question_id']}.json")
            expected_turns = 15 if game == "g4" else 10
            if (len(question["turns"]) != expected_turns
                    or len(answer["turns"]) != expected_turns):
                raise ValueError(f"{game}/{case}: wrong turn count")
            for turn in question["turns"]:
                choices = common.legal_actions(game, source, turn["source_round"] - 1)
                if not choices or not turn["prompt"]:
                    raise ValueError(f"{game}/{case}: missing prompt or legal moves")
        counts[game] = counts.get(game, 0) + 1
    print(f"level{level} ready: {counts}; total={sum(counts.values())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", required=True, type=int, choices=range(5),
                        help="Opponent level to run: 0, 1, 2, 3, or 4")
    parser.add_argument("--models", nargs="+", choices=list(common.MODELS),
                        default=list(common.MODELS), help="Default: all four Qwen3 models")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--max-num-seqs", type=int, default=24)
    parser.add_argument("--check-only", action="store_true",
                        help="Validate inputs without loading models or writing output")
    args = parser.parse_args()
    if args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be positive")
    gpu_ids = [int(value) for value in args.gpus.split(",")]
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)) or any(gpu < 0 for gpu in gpu_ids):
        parser.error("--gpus must contain distinct nonnegative GPU IDs")
    check_only(args.level)
    if args.check_only:
        return
    for model in args.models:
        run_model(args.level, model, gpu_ids, args.max_num_seqs)


if __name__ == "__main__":
    main()
