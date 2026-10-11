Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G8: Four-player threshold public-goods game. You observe three program-controlled opponents in fixed seats. All three share one unknown cognitive level throughout this case; predict that shared level. Each round, each player simultaneously contributes an integer in [0,U]. If total contributions reach threshold T, everyone receives a public reward of 6; otherwise no public reward is paid. Each player always pays the cost of their own contribution, at 1 per unit. Realized net payoffs are not shown.
Level 0: Choose the integer nearest T/4, rounding an exact half-integer downward.
Level k (1 <= k <= 5): Assume the other three players use their complete Level (k-1) policies. Choose a legal contribution maximizing 6 times the probability that the total reaches T, minus your own contribution. Randomize uniformly among tied best contributions.

Observations through the current round:
{{history}}
