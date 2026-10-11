G2: Two-player gap-bonus number choice. Both players simultaneously choose integers in the inclusive interval [L,U]. Your chosen number is your base payoff. If your number is exactly d less than the opponent's, you also receive B=U-L+10.
Level 0: Choose U.
Level k (1 <= k <= 5): If the opponent's Level (k-1) choice is x and x-d >= L, choose x-d; otherwise choose U.
