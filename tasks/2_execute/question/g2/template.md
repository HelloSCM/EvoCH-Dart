Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G2: Two-player gap-bonus number choice. Both players simultaneously choose integers in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive B=U-L+10.
Level 0: Choose U.
Level k (1 <= k <= 5): If the opponent's Level (k-1) choice is x and x-d >= L, choose x-d; otherwise choose U.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
