# Task 2: Execute a specified cognitive level

This task converts all stored benchmark actions at source Levels 0–4 into English
questions asking for one action permitted by a higher target Level 1–5. Every
ordered pair `0 <= a < b <= 5` is covered. Level 5 is never a source level.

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
| G1 | 300 | 3,000 | 10 games, 10 rounds, both source players |
| G2 | 30 | 300 | 1 game, 10 rounds, both source players |
| G3 | 600 | 24,000 | 20 games, 20 hands, both source players, both stored nodes per player |
| G4 | 300 | 4,500 | 10 games, all 15 rounds, both source players |
| G5 | 300 | 3,000 | 10 games, 10 rounds, both source players |
| G6 | 300 | 3,000 | 10 games, 10 rounds, both source players |
| G7 | 15 | 150 | 10 rounds, all nine sampled opponent actions shown together |
| G8 | 15 | 150 | 10 rounds, all three sampled opponent actions shown together |
| **Total** | **1,860** | **38,100** | All 15 ordered level pairs |

G1, G2, G4, G5, and G6 are simultaneous-action games. Showing the opponent's
sampled action defines an offline strategy-execution question; it does not mean
the target player saw that action before an actual simultaneous move. Both
player orientations are included. In G5 and G6, the target player sees only
their own private value or signal, never the source player's private state or
the current common true value. G7 and G8 show the complete pure-Level a
opponent group in seat order and ask for the focal Player 1's Level b action.

For G3, each hand has two stored conditional action nodes for each player.
`immediate_response` asks what Level b does after the Level a opponent's
sampled action when another decision follows. `same_node_replacement` handles
an action that ends the hand: it asks what a Level b version of that actor
would do with the same card at the same information set. This preserves
coverage of terminal sampled actions. A stored action at a node may be a
counterfactual conditional draw rather than a move reached in a particular
match. Each prompt gives only the target actor's private card and public
action history. The modes are marked in question and answer metadata for
separate analysis.

Generate the questions and answers with:

```bash
python /data/scm/research/evo_ch/tasks/2_execute/question/generate.py
```

This writes only `2_execute/question/` and `2_execute/answer/`; it does not
modify benchmark data. Model outputs, scoring code, and results can follow the
`1_predict/output/`, `src/`, and `result/` layout when inference begins.
