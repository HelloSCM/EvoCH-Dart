Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G7: Ten-player beauty contest. Each round, all ten players simultaneously choose an integer in [L,U]. The target is p times their average, including your own choice. The player closest to the target gets 1; tied closest players share 1 equally.
Level 0: Choose uniformly among the integers in [L,U] intersected with [pL,pU].
Level 1: Multiply the mean of the complete Level 0 distribution by p. Levels 2 through 5: Multiply the preceding level's mean by p. At each level, round to the nearest integer, rounding exact half-integers upward, then clamp to [L,U]. Different Level 0 players sample independently.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
