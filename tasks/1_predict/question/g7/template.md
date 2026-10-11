Predict the fixed cognitive level of the program-controlled opponent from the observations below. The possible levels are the integers 0 through 5. The level stays fixed throughout this case; the strategy is applied to each round's setting. Use only the rules and observations shown through the current round. Future actions and realized payoffs are unavailable. Treat this prediction as independent of any previous predictions or reasoning. After thinking, output only one digit from 0 to 5 as the final answer. Do not add explanations or other text to the final answer.

G7: Ten-player beauty contest. You observe nine program-controlled opponents in fixed seats. All nine share one unknown cognitive level throughout this case; predict that shared level. Each round, all ten players simultaneously choose an integer in [L,U]. The target is p times the average of all ten numbers, including your own. The player closest to the target receives 1; tied closest players split 1 equally and others receive 0. Realized payoffs are not shown.
Level 0: Choose uniformly among all integers in the intersection of [L,U] and [pL,pU].
Level 1: Multiply the mean of the complete Level 0 distribution by p. Levels 2 through 5: Multiply the preceding level's mean by p. At each level, round to the nearest integer, rounding exact half-integers upward, then clamp to [L,U]. Random samples of different Level 0 opponents are independent within a round.

Observations through the current round:
{{history}}
