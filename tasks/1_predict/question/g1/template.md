Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G1: Two-player matrix game. You observe Player 2 and predict that player's level. Both players see the complete payoff matrix for the round and act simultaneously. Each cell is (Player 1 payoff, Player 2 payoff); rows are Player 1's actions and columns are Player 2's actions. Higher payoff is better.
Level 0: For each of your own actions, average your payoff over all possible opponent actions; choose the action with the highest average payoff.
Level k (1 <= k <= 5): Assume the opponent chooses its Level (k-1) action and choose the action that maximizes your own payoff. The best action at every level is unique in each round.

Observations through the current round:
{{history}}
