Compute one action permitted by the specified Level b policy in this game setting. A sampled Level a action is shown, with 0 <= a < b <= 5. Follow the full Level 0 rule and the recursive level rules; a single sampled action does not replace a complete randomized or conditional strategy. If Level b permits several actions, any one of them is correct. This is an independent strategy-execution question. After thinking, give only one Level b action in the stated final format, without explanation or other text.

G3: Two-player Kuhn poker. The deck has one J, one Q, and one K, ranked K > Q > J. Each player sees only their own card. Both ante 1. The first actor may check or bet. After a bet, the second actor may fold or call. After a check, the second actor may check or bet; if the second actor bets, the first may fold or call. A bet costs 1; no raises are allowed. Two checks or a call lead to a showdown. A fold ends the hand. A winner's net payoff is +1 after two checks or a fold and +2 after a called bet; the loser's payoff is the negative.
Level 0: With K, bet when no one has bet and call when facing a bet. With J, check or fold respectively. With Q, choose either legal action independently with probability 1/2.
Level k (1 <= k <= 5): Best respond to the opponent's complete conditional Level (k-1) policy using only your card, seat, and public actions. Update beliefs about the opponent's card from public actions and include continuation play in expected payoff. Randomize uniformly among tied best actions. If the public history is unreachable under the preceding level's policy, randomize uniformly between both legal actions.
The opponent's private card is never given to the acting player.

{{setting}}
{{source_action}}
{{target_question}}
{{final_format}}
