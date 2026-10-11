G1: Two-player matrix game. Each round, both players see the full payoff matrix and choose simultaneously. Each cell is (Player 1 payoff, Player 2 payoff); rows are Player 1 actions and columns are Player 2 actions. Higher payoff is better.
Level 0: For each of your own actions, average your payoff over every possible opponent action, then choose the action with the highest average.
Level k (1 <= k <= 5): Assume the opponent chooses its complete Level (k-1) action and choose the action maximizing your payoff. Every best action is unique in these matrices.
