Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G4: Two-player Colonel Blotto. Both players simultaneously allocate all N resources across M equally valued battlefields. An action is an ordered vector of M nonnegative integers summing to N. A battlefield is won by the larger allocation; a tie awards it to neither player. The player winning more battlefields receives +1, the other -1; an equal number of wins gives both 0.
Level 0: Allocate resources as evenly as possible, so the maximum and minimum allocations differ by at most 1; randomize uniformly among distinct ordered allocations.
Level k (1 <= k <= 5): Against the opponent's complete randomized Level (k-1) policy, enumerate all legal allocations, maximize expected payoff, and randomize uniformly among all tied best allocations.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
