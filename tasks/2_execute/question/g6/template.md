Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G6: Two-player common-value auction. Each round, a common true value V is uniform on the integers 20,...,90. Each player independently draws an integer error from -10,...,10 and sees only their own signal s=V+error. Both simultaneously bid an integer from 0 to 100. The higher bid wins the whole item and pays its bid; on a tie, each gets half the item and pays half their bid. Net payoff is the value of the share minus payment.
Level 0: Bid your own signal s.
Level k (1 <= k <= 5): Assume the opponent's complete Level (k-1) signal-to-bid policy. Condition on your own signal, the posterior over V, and the conditional distribution of the opponent's signal. Choose the bid maximizing expected net payoff, breaking ties toward the lower bid.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
