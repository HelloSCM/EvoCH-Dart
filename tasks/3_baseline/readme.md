# Task 3: Direct-play LLM baseline

This task asks an LLM to choose legal actions to maximize its own game reward.
Prompts are in English and state only the game mechanics and player-visible
information. They never state cognitive levels, the opponents' policy rules,
the current simultaneous opponent actions, or hidden private values/signals.
There is no unique gold LLM action; model actions are evaluated with each
benchmark game's `score/score.py` against the hidden program opponent actions.

## Conditions and layout

```text
3_baseline/
├── readme.md
├── src/
│   ├── generate.py
│   └── poker_runtime.py
├── level0/ ... level4/
│   ├── question/g1/ ... g8/
│   ├── answer/g1/ ... g8/
│   ├── output/g1/ ... g8/
│   ├── result/g1/ ... g8/
│   └── analysis/
└── independent/
    └── (same question, answer, output, result, analysis layout)
```

In `level0` through `level4`, one case fixes a pure program-opponent level
throughout a benchmark game. At source round `t`, the prompt contains the
current player-visible setting and settings plus opponent actions from rounds
`1` through `t-1`. It excludes Player 1's actions from previous rounds, all
round results and rewards, and the current opponent move. For G5/G6, Player 1's
own past value/signal is part of the setting that was visible to that player;
the opponent's value/signal and G6's realized true value are not shown. G7/G8
retain stable public opponent seat names across the history.

In `independent`, every decision starts without information from earlier
rounds or hands. G1–G6 cover pure opponent Levels 0–5. G7/G8 cover their six
pure and five mixed configurations. The case ID `Cxx` is shuffled and does not
encode the hidden level or profile. The directory name is evaluator metadata,
not prompt text.

For G1, G2, and G4–G8, each question JSON contains independent `turns`.
Send **only one** `turns[i].prompt` to the model for that decision. The prompt
already includes the game rules and all allowed information. Never send the
whole JSON, its future turns, any `answer/` file, or `original/` data to the
model. `final_regex` is a syntax constraint; the scorer checks full legality,
including G4's resource sum and numeric bounds. The matching answer JSON
stores each round's hidden opponent action and profile for scoring.

## G3: live hand branches

G3 has 20 hands per benchmark game, with Player 1 acting first and second in
balanced pairs. Each `question/g3/<case_id>.json` stores Player 1's visible
card and seat for each hand; the matching `answer/g3/` file stores Player 2's
hidden conditional actions. A single fixed prompt sequence cannot represent
later hand nodes because they depend on the LLM's earlier move in that hand.

Use `src/poker_runtime.py` to construct each reached decision prompt. For
example:

```python
from poker_runtime import load_case, next_prompt

question, answer, game = load_case("level2", "G3-Q01-C01")
completed = []
for hand_number in range(1, 21):
    history = []
    while True:
        step = next_prompt(question, answer, game, hand_number, history,
                           completed_histories=completed)
        history = step["public_history"]
        if step["terminal"]:
            break
        # Send only step["prompt"] to the LLM; parse one of step["legal_actions"].
        llm_action = ...
        history = [*history, llm_action]
    # Score this completed hand with the benchmark scorer, then retain history.
    completed.append(history)
```

For an independent case, pass `completed_histories=()` for every hand. For a
historical case, pass all earlier completed hands. The renderer includes the
current hand's full public action sequence and Player 1's private card. Its
cross-hand history includes each earlier hand's seat, own card, and opponent
actions with their public decision nodes; it omits past Player 1 actions,
showdown cards, results and rewards. Within the current hand, Player 1's own
earlier action is part of the public sequence needed to identify the reached
decision node. The runtime reads the answer only to advance Player 2's actual
reached moves; no hidden field enters `step["prompt"]`.

## Coverage and regeneration

Each historical directory contains 63 cases: G1 10, G2 1, G3 20, G4 10,
G5 10, G6 10, G7 1 and G8 1. Across the five levels there are 315 cases.
The independent directory has 388 cases: 60, 6, 120, 60, 60, 60, 11 and 11
for G1–G8 respectively. G4 uses all 15 original rounds per game; G3 uses all
20 original hands per game.

## Run a historical level

From the repository root, select one opponent level with `--level 0` through
`--level 4`. By default, the script runs Qwen3-4B, 8B, 14B, and 30B-A3B in
sequence, using ten GPUs with one vLLM instance per GPU and no tensor parallelism:

```bash
conda run -n scm python tasks/3_baseline/run_level.py --level 2
```

To run one model or check the input files without loading a model:

```bash
conda run -n scm python tasks/3_baseline/run_level.py --level 2 --models qwen3-4b
python tasks/3_baseline/run_level.py --level 2 --check-only
```

`--gpus 0,1,...` and `--max-num-seqs 24` can be changed. Each model receives an
8,192-token thinking budget plus 128 tokens for its final action. G3 hands run
sequentially so each prompt includes the preceding hands' visible history.
The script reads `levelN/question/` and `levelN/answer/` and writes only to
`levelN/output/`: case files in `output/g*/<model>/`, worker logs in
`output/_logs/<model>/`, and model runtime reports in `output/_runs/`. A rerun
skips complete case files and fills missing ones. It generates actions and
trajectories; payoff scoring is a separate step.

Regenerate question and answer files with:

```bash
python /data/scm/research/evo_ch/tasks/3_baseline/src/generate.py
```

This script reads the benchmark and writes only this task's `question/` and
`answer/` trees. It does not change existing model `output/` or `result/` files.
