Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G2: Two-player gap-bonus number choice. You observe Player 2 and predict that player's level. Each player simultaneously chooses an integer in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive bonus B=U-L+10. Each round's L, U, d, and B are shown; realized payoffs are not.
Level 0: Choose U.
Level k (1 <= k <= 5): If the opponent's Level (k-1) choice is x and x-d >= L, choose x-d; otherwise choose U.

Observations through the current round:
{{history}}
