Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G5: Two-player private-value auction. You are Player 1. Observe Player 2's bids and predict that player's level. In each round, each player independently draws an integer private value v uniformly from [1,K] and sees only their own value. Both simultaneously bid an integer b with 0 <= b < v. The higher bidder gets the whole item and pays their own bid. On a tie, each receives half an item and pays half their own bid. Bids are revealed after the round; the opponent's value and realized payoffs are hidden.
Level 0: Choose uniformly among all legal bids 0,...,v-1.
Level k (1 <= k <= 5): Assume the opponent's complete conditional Level (k-1) bidding policy and a uniform prior over the opponent's value. Choose a legal bid that maximizes your expected net payoff; choose the lower bid on a tie.

Observations through the current round:
{{history}}
