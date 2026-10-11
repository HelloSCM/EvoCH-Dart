"""Explicit finite level-k / CH generators, never prompt-assigned LLM labels.

Ties are uniform. Trembling is applied after computing a best response. In CH,
each opponent's lower type is drawn once per game and inferred along the hand;
we do not average behavioural strategies afresh at every poker node.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from .config import HierarchyConfig
from .games.kuhn import KuhnGame, KuhnState
from .util import best_response_distribution, normalize, poisson_lower_weights, tremble


def lower_weights(spec, level):
    weights = np.zeros(spec.max_level + 1)
    if spec.model == 'level_k':
        weights[level - 1] = 1
    else:
        weights[:level] = poisson_lower_weights(level, spec.ch_tau)
    return weights


def level0_distribution(spec, legal, player, *, game, private=None, history=()):
    uniform = normalize(np.asarray(legal, dtype=float))
    if spec.level0 == 'uniform':
        return uniform
    if spec.level0 in ('card_strength', 'task_natural', 'task_natural_v4') and game.task_id == 'G4':
        if private is None:
            raise ValueError('card_strength L0 is only defined for poker')
        biased = np.array([1 - private / game.n, private / game.n])
    elif spec.level0 in ('task_natural', 'task_natural_v4'):
        if game.task_id in ('G1', 'G2', 'G5'):
            if spec.level0 == 'task_natural_v4' and game.task_id == 'G2':
                # A bounded unimodal anchoring distribution is a more natural
                # non-strategic Beauty baseline than an exactly flat prior and
                # preserves finite recursive depth in the two-player version.
                values = np.asarray(game.action_values, dtype=float)
                midpoint = 0.5 * (values[0] + values[-1])
                scale = max((values[-1] - values[0]) / 6, 1.0)
                biased = normalize(np.exp(-0.5 * ((values - midpoint) / scale) ** 2))
            else:
                biased = uniform
        elif game.task_id == 'G8':
            allocations = np.asarray(game.action_values, dtype=float)
            imbalance = np.sum((allocations - allocations.mean(axis=1, keepdims=True)) ** 2, axis=1)
            biased = normalize(np.isclose(imbalance, imbalance.min(), atol=1e-12, rtol=0).astype(float))
        elif game.task_id == 'G11':
            fair_share = game.config.threshold / game.n
            distances = np.abs(np.asarray(game.action_values, dtype=float) - fair_share)
            fair = np.isclose(distances, distances.min(), atol=1e-12, rtol=0).astype(float)
            if spec.level0 == 'task_natural_v4':
                # Non-strategic public-goods populations plausibly contain
                # both free-riding and equal-share anchors.
                fair[0] += fair.sum()
            biased = normalize(fair)
        else:
            raise ValueError(f'No task-natural Level-0 rule for {game.task_id}')
    else:
        ids = np.flatnonzero(legal)
        choice = ids[-1] if spec.level0 == 'high' else ids[0]
        if spec.level0 == 'role_biased':
            choice = ids[player % len(ids)]
        biased = np.zeros(len(legal)); biased[choice] = 1
    return (1 - spec.level0_bias) * uniform + spec.level0_bias * biased


class StaticHierarchy:
    def __init__(self, game, spec: HierarchyConfig):
        spec.validate()
        self.game, self.spec = game, spec
        self.tables = np.zeros((game.n, spec.max_level + 1, len(game.type_values), game.m))
        for level in range(spec.max_level + 1):
            for player in range(game.n):
                others = None
                if level:
                    lower = lower_weights(spec, level)
                    others = {p: np.einsum('k,kta,t->a', lower, self.tables[p], game.type_prior)
                              for p in range(game.n) if p != player}
                for t, private in enumerate(game.type_values):
                    legal = game.legal_mask(player, private)
                    if level == 0:
                        policy = level0_distribution(spec, legal, player, game=game, private=private)
                    else:
                        values = game.expected_action_values(player, others, private)
                        policy = best_response_distribution(values, legal)
                    self.tables[player, level, t] = tremble(policy, spec.epsilon, legal)

    def policy(self, player, level, private=None, history=()):
        if not 0 <= level <= self.spec.max_level:
            raise ValueError('Level outside generated support')
        t = self.game.type_values.index(private)
        return self.tables[player, level, t].copy()

    def marginal(self, player, level):
        return self.game.type_prior @ self.tables[player, level]

    def equivalent_levels(self, player, level):
        return [k for k in range(self.spec.max_level + 1)
                if np.allclose(self.tables[player, level], self.tables[player, k], atol=1e-10, rtol=0)]


class KuhnSolver:
    """Best response over information sets, with a joint hidden-world posterior.

Weights are over (deal, opponent type vector). Own past actions are interventions,
not evidence about hidden cards. Opponent actions supply likelihoods. The solver
maximizes future actions in the hand and integrates every chance/type branch.
"""
    def __init__(self, hierarchy, player, level_prior):
        self.hierarchy, self.game, self.player = hierarchy, hierarchy.game, player
        self.opponents = tuple(p for p in range(self.game.n) if p != player)
        self.level_vectors = np.array(list(product(range(hierarchy.spec.max_level + 1),
                                                  repeat=len(self.opponents))), dtype=int)
        level_prior = normalize(np.asarray(level_prior).reshape(-1))
        if len(level_prior) != len(self.level_vectors):
            raise ValueError('Wrong joint type prior size')
        positive = level_prior > 0
        levels = self.level_vectors[positive]
        probs = level_prior[positive]
        self.cards = np.repeat(self.game.deal_array, len(levels), axis=0)
        self.levels = np.tile(levels, (len(self.game.deals), 1))
        self.prior = np.tile(probs, len(self.game.deals)) / len(self.game.deals)
        self._prob_cache, self._return_cache = {}, {}

    def opponent_probs(self, history):
        if history not in self._prob_cache:
            p = self.game.current_player(history)
            col = self.opponents.index(p)
            self._prob_cache[history] = np.array([
                self.hierarchy.tables[p][int(k)][(int(c), history)]
                for c, k in zip(self.cards[:, p], self.levels[:, col])])
        return self._prob_cache[history]

    def conditional_weights(self, card, history):
        self.game.validate_history(history)
        weights = self.prior * (self.cards[:, self.player] == card)
        for t, action in enumerate(history):
            prefix = history[:t]
            if self.game.current_player(prefix) != self.player:
                weights *= self.opponent_probs(prefix)[:, action]
        if weights.sum() <= 0:
            # Explicit off-path convention when a zero-tremble model assigns no reach.
            weights = self.prior * (self.cards[:, self.player] == card)
        return normalize(weights)

    def solve(self, card, history=(), weights=None, continuation=None, maximize=True):
        if not 0 <= card <= self.game.n:
            raise ValueError('Invalid own card')
        weights = self.conditional_weights(card, history) if weights is None else normalize(weights)
        policy, action_values = {}, {}
        def value(h, w):
            mass = w.sum()
            if mass <= 1e-300:
                return 0.0
            if self.game.terminal(h):
                if h not in self._return_cache:
                    self._return_cache[h] = np.array([
                        self.game.returns(KuhnState(tuple(c), h))[self.player] for c in self.cards])
                return float(w @ self._return_cache[h])
            p = self.game.current_player(h)
            if p != self.player:
                probs = self.opponent_probs(h)
                return sum(value(h + (a,), w * probs[:, a]) for a in (0, 1))
            q = np.array([value(h + (a,), w) / mass for a in (0, 1)])
            selected = (best_response_distribution(q if maximize else -q) if continuation is None
                        else continuation[(card, h)])
            policy[(card, h)] = selected
            action_values[h] = q
            return float(mass * (selected @ q))
        expected = value(history, weights)
        return expected, action_values, policy

    def card_marginal(self, weights, player):
        return np.bincount(self.cards[:, player], weights=weights, minlength=self.game.n + 1)


class KuhnHierarchy:
    def __init__(self, game: KuhnGame, spec: HierarchyConfig):
        spec.validate()
        self.game, self.spec = game, spec
        self.tables = [[{} for _ in range(spec.max_level + 1)] for _ in range(game.n)]
        for level in range(spec.max_level + 1):
            for player in range(game.n):
                solver = None
                if level:
                    w = lower_weights(spec, level)
                    prior = w
                    for _ in range(game.n - 2):
                        prior = np.multiply.outer(prior, w)
                    solver = KuhnSolver(self, player, prior)
                for card, history in game.infosets(player):
                    if level == 0:
                        policy = level0_distribution(spec, np.ones(2, dtype=bool), player,
                                                     game=game, private=card, history=history)
                    else:
                        _, qs, _ = solver.solve(card, history)
                        policy = best_response_distribution(qs[history])
                    self.tables[player][level][(card, history)] = tremble(policy, spec.epsilon)

    def policy(self, player, level, private=None, history=()):
        if not 0 <= level <= self.spec.max_level:
            raise ValueError('Level outside generated support')
        return self.tables[player][level][(private, history)].copy()

    def equivalent_levels(self, player, level):
        table = self.tables[player][level]
        return [k for k in range(self.spec.max_level + 1)
                if all(np.allclose(v, self.tables[player][k][key], atol=1e-10, rtol=0)
                       for key, v in table.items())]


def make_hierarchy(game, spec):
    return KuhnHierarchy(game, spec) if game.is_sequential else StaticHierarchy(game, spec)
