Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G8: Four-player threshold public-goods game. Each player simultaneously contributes an integer in [0,U]. If total contributions reach T, all players receive a public reward of 6; otherwise they get no public reward. Each player always pays their own contribution cost at 1 per unit.
Level 0: Choose the integer nearest T/4, rounding an exact half-integer downward.
Level k (1 <= k <= 5): Assume all other three players use their complete Level (k-1) policies. Choose a legal contribution maximizing 6 times the probability that total contribution reaches T, minus your own contribution. Randomize uniformly among tied best contributions.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
