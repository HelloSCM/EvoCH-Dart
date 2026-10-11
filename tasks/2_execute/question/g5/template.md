Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G5: Two-player private-value auction. Each round, both players independently draw an integer private value v uniformly from 1,...,K and see only their own value. Both simultaneously bid an integer b with 0 <= b < v. The higher bid wins the entire item and pays its bid. On a tie, each receives half the item and pays half their bid. Net payoff is value of the share minus payment.
Level 0: Choose uniformly among the legal bids 0,...,v-1.
Level k (1 <= k <= 5): Assume the opponent's complete conditional Level (k-1) bidding policy and a uniform prior on its private value. Choose the legal bid with the greatest expected net payoff, breaking ties toward the lower bid.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
