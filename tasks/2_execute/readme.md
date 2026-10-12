# Task 2: Execute a specified cognitive level

This task converts program-opponent actions at source Levels 0–4 into English
questions asking for Player 1's action at a higher target Level 1–5. Every
ordered pair `0 <= a < b <= 5` is covered. Level 5 is never a source level.
For G1–G6 the source is Player 2; for G7–G8 it is the program-opponent group.

## Files

```text
2_execute/
├── readme.md
├── question/
│   ├── generate.py
│   └── g1/ ... g8/
│       ├── rules.md
│       ├── template.md
│       ├── original/<source_question_id>.json
│       └── <case_id>.json
└── answer/
    └── g1/ ... g8/<case_id>.json
```

Each question JSON has one or more independent `turns`. Send **only one**
`turns[i].prompt` to a model per request. The prompt is self-contained: it states
the game rules, Level 0 policy, recursive Level k policy, public setting,
sampled Level a action, target Level b, and final output format. The model may
think, but its final answer must consist of **one action only**. If the Level b
policy allows multiple actions, any one is accepted. A sampled Level a action
is an example; randomized and conditional strategies must be derived from the
complete rules, rather than treating one draw as the whole strategy.

`turns[i].final_regex` restricts the final response to the **game-legal action
space**, not to the target policy's correct answers. There are no multiple-choice
options or option indices. For G4, the response is a compact JSON allocation
such as `[0,2,2]`; for G3 it is one action word. Other numeric games require
one integer. Apply the regex only after thinking if the inference engine
supports separate reasoning and final-answer constraints.

The corresponding answer file records the sampled Level a action and the
complete `accepted_actions` set for each turn. Score a response as correct if
its parsed action belongs to that set. `sampled_target_action` is included as a
cross-check where the benchmark contains a target player's draw; it is **not**
the sole correct answer. The generation script validates that all stored draws
belong to their respective complete policy supports.

## Coverage

| Game | Cases | Independent prompts | Coverage |
|---|---:|---:|---|
| G1 | 150 | 1,500 | 10 games, 10 rounds, Player 2 source |
| G2 | 15 | 150 | 1 game, 10 rounds, Player 2 source |
| G3 | 300 | 4,661 | 20 games, 20 hands, Player 2 decisions followed by Player 1 decisions |
| G4 | 150 | 2,250 | 10 games, all 15 rounds, Player 2 source |
| G5 | 150 | 1,500 | 10 games, 10 rounds, Player 2 source |
| G6 | 150 | 1,500 | 10 games, 10 rounds, Player 2 source |
| G7 | 15 | 150 | 10 rounds, all nine sampled opponent actions shown together |
| G8 | 15 | 150 | 10 rounds, all three sampled opponent actions shown together |
| **Total** | **945** | **11,861** | All 15 ordered level pairs; Player 1 is always the target |

G1, G2, G4, G5, and G6 are simultaneous-action games. Showing the opponent's
sampled action defines an offline strategy-execution question; it does not mean
Player 1 saw that action before an actual simultaneous move. In G5 and G6,
Player 1 sees only their own private value or signal, never the source player's private state or
the current common true value. G7 and G8 show the complete pure-Level a
opponent group in seat order and ask for the focal Player 1's Level b action.

For G3, each hand has two stored conditional action nodes for Player 2.
Only `immediate_response` nodes where Player 1 acts after Player 2 are kept.
Player 2 actions that end the hand have no subsequent Player 1 decision and
are excluded. A stored action at a node may be a counterfactual conditional
draw rather than a move reached in a particular match. Each prompt gives
only Player 1's private card and public action history.

## Relationship to Task 1

The intended offline composition uses **model outputs from both tasks**, not
the Task 2 gold `accepted_actions` as Player 1's move. First run the LLM on
each Task 2 prompt and save its sampled final action, including incorrect
outputs for analysis. Invalid attempts are retained when a retry succeeds.
For a Task 1 prediction after observation turn
`t`, find the next selected source round in the same benchmark game, set
`(a, b) = (predicted level, predicted level + 1)`, and look up the matching
Task 2 **LLM output** for that round. Score that Player 1 action against the
program opponent's *actual* next-round action with the benchmark scorer.
The Task 2 answer is used only to measure execution accuracy. For G4 with
four battlefields, selected observation rounds jump from source round 5 to 11;
use `source_round` for alignment. Observation turn 10 has no next selected
round within that Task 1 case.

This yields an offline predict-then-execute result under the existing Task 2
prompt conditions. In simultaneous-action games, the Task 2 prompt includes
a sampled Level a opponent action from the current round. Treat it as a
hypothetical sample from the predicted policy, not an observed current move.
For G5/G6 the stored sample is based on the opponent's actual private
value/signal, so a fully player-visible rollout would need to draw a separate
hypothetical private state instead. G3 requires replaying reached poker
branches: its Task 1 histories were generated with a Level 0 Player 1, and
different Player 1 actions can change subsequent observed histories. Task 2
currently covers only Player 1 responses after Player 2 acts, not Player 1
opening decisions. The inference command below produces Task 2 actions; the
offline composition described here requires additional branch replay for G3.

Generate the questions and answers with:

```bash
python tasks/2_execute/question/generate.py
```

This writes only `2_execute/question/` and `2_execute/answer/`, removes the
former Player 1 source cases, and does not modify benchmark data. Model
outputs are written only under `2_execute/output/`.

## Run model inference

Use the `scm` Conda environment. First validate the input files or run a small
sample from every game:

```bash
conda run -n scm python tasks/2_execute/run.py --check-only
conda run -n scm python tasks/2_execute/run.py --smoke
```

The smoke run samples three independent turns per game and model (24 prompts
per model) on the first GPU in `--gpus`. It writes turn records and timing
reports under `2_execute/output/_smoke/`.

Run all four models on all Task 2 questions with the ten GPU default:

```bash
conda run --no-capture-output -n scm python tasks/2_execute/run.py
```

The default model order is 4B, 14B, 30B-A3B, then 8B.
Within each model, G3 is queued last.
The terminal prints completed cases, completed prompts, percentage, elapsed
time, and a rough remaining-time estimate for each model. It refreshes after
every ten new cases or 30 seconds. `--no-capture-output` makes these updates
visible immediately through `conda run`.

Use `--models qwen3-4b qwen3-8b` to select models, `--gpus 0,1,2,3` to select
GPU IDs, or `--max-num-seqs 24` to tune concurrent requests per GPU. Each GPU
loads one independent model replica (tensor parallelism 1); a shared case queue
balances work across GPUs. Finished case files are validated and skipped on a
rerun. Full outputs are in `2_execute/output/g1/` through `g8/`, grouped by
model, with worker logs in `output/_logs/` and model timing reports in
`output/_runs/`.

Each turn is an independent chat request with an 8,192 token thinking budget.
After thinking, the final output is constrained to one action legal in that
game state. The constraint uses the game rules and source question, never the
gold `accepted_actions`. An invalid or missing final action is retried once
with a new seed; if it still fails, the run raises an error and does not save
that case as complete. The raw output, parsed action, token counts, and retry
records are retained in the output JSON.
