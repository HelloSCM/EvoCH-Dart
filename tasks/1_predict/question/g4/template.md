Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G4: Two-player Colonel Blotto. You observe Player 2 and predict that player's level. Each round, both players simultaneously allocate all N resources across M equally valued battlefields. An action is an ordered vector of M nonnegative integers summing to N. A player wins a battlefield by allocating more there; a tie gives that battlefield to neither player. The player winning more battlefields gets net payoff +1 and the other gets -1; if they win the same number, both get 0. Realized payoffs are not shown.
Level 0: Allocate N as evenly as possible, so allocations differ by at most 1 across battlefields; choose uniformly among distinct ordered allocations.
Level k (1 <= k <= 5): Assume the opponent uses its complete randomized Level (k-1) policy. Enumerate all legal allocations, maximize expected payoff, and choose uniformly among tied best allocations.

Observations through the current round:
{{history}}
