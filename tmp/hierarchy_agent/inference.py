"""Same-information Bayesian references and executable opponent sessions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .games.kuhn import KuhnState
from .hierarchy import KuhnSolver
from .util import normalize


@dataclass(frozen=True)
class Protocol:
    hierarchy: dict
    level_prior: list[float]
    feedback_mode: str = 'actions'
    change_probability: float = 0.0
    label_reliability: float = 0.8

    @classmethod
    def default(cls, spec, **kwargs):
        return cls(spec.to_dict(), [1/(spec.max_level+1)]*(spec.max_level+1), **kwargs)

    def validate(self):
        k = self.hierarchy['max_level'] + 1
        if len(self.level_prior) != k or not np.isclose(sum(self.level_prior), 1):
            raise ValueError('Prior must sum to one over the full level support')
        normalize(self.level_prior)
        if self.feedback_mode not in ('actions', 'reward_only'):
            raise ValueError('Unknown feedback mode')
        if not 0 <= self.change_probability <= 1 or not 0 <= self.label_reliability <= 1:
            raise ValueError('Invalid change / label probability')
        if k == 1 and self.change_probability:
            raise ValueError('A level change requires at least two levels')

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Trace:
    """Evaluator-only internal state. Public export is an explicit projection."""
    round_index: int
    actions: tuple[int, ...]
    private_types: tuple
    rewards: tuple[float, ...]
    revealed_players: tuple[int, ...]
    levels: tuple[int | None, ...]


def play_round(hierarchy, levels, rng, round_index=0, focal=0, choose=None):
    game = hierarchy.game
    if len(levels) != game.n or any(k is not None and not 0 <= k <= hierarchy.spec.max_level for k in levels):
        raise ValueError('A valid level (or focal None) is required per seat')
    if any(levels[p] is None for p in range(game.n) if p != focal):
        raise ValueError('Program opponents require an actual generated level')
    def select(p, private, history):
        if p == focal and choose is not None:
            return choose(private, history)
        policy = (np.ones(game.m)/game.m if levels[p] is None and game.is_sequential else
                  normalize(game.legal_mask(p, private)) if levels[p] is None else
                  hierarchy.policy(p, levels[p], private, history))
        return int(rng.choice(game.m, p=policy))
    if game.is_sequential:
        state = game.reset(rng)
        while not game.terminal(state.history):
            p = game.current_player(state.history)
            state = game.step(state, select(p, state.cards[p], state.history))
        active = game.active_players(state.history)
        revealed = active if len(active) > 1 else ()
        return Trace(round_index, state.history, state.cards, game.returns(state), revealed, tuple(levels))
    private = game.sample_types(rng)
    actions = tuple(select(p, private[p], ()) for p in range(game.n))
    rewards = game.realized_payoff(actions, private, rng)
    return Trace(round_index, actions, private, rewards, (), tuple(levels))


class TypeBelief:
    """Joint opponent level distribution, allowing correlations after feedback.

The public change process changes one uniformly selected opponent to a uniformly
selected different level with the specified per-round probability. Disclosures
describe the CURRENT round and are applied after filtering earlier histories.
"""
    def __init__(self, hierarchy, focal, protocol):
        protocol.validate()
        if hierarchy.game.is_sequential and protocol.feedback_mode != 'actions':
            raise ValueError('Poker requires its public betting history; reward-only is a static-game intervention')
        self.hierarchy, self.game, self.focal, self.protocol = hierarchy, hierarchy.game, focal, protocol
        self.opponents = tuple(p for p in range(self.game.n) if p != focal)
        self.k = hierarchy.spec.max_level + 1
        self.vectors = tuple(product(range(self.k), repeat=len(self.opponents)))
        self.q = np.array([np.prod([protocol.level_prior[k] for k in row]) for row in self.vectors])
        self.q = normalize(self.q)

    def transition(self):
        hazard = self.protocol.change_probability
        if not hazard:
            return
        shape = (self.k,)*len(self.opponents)
        prior = self.q.reshape(shape)
        new = (1-hazard)*prior
        for axis in range(len(self.opponents)):
            new += hazard/len(self.opponents)/(self.k-1) * (prior.sum(axis=axis,keepdims=True)-prior)
        self.q = normalize(new.ravel())

    def observe(self, trace: Trace):
        likelihood = (self._kuhn_likelihood(trace) if self.game.is_sequential
                      else self._static_likelihood(trace))
        posterior = self.q * likelihood
        if posterior.sum() <= 0:
            raise ValueError('Observed history has zero probability under the stated public model')
        self.q = normalize(posterior)

    def _static_likelihood(self, trace):
        h, g = self.hierarchy, self.game
        if self.protocol.feedback_mode == 'actions':
            return np.array([np.prod([h.marginal(p, k)[trace.actions[p]]
                                     for p, k in zip(self.opponents, row)]) for row in self.vectors])
        # Full joint summation: own reward is evidence that can correlate types.
        likelihood = np.zeros(len(self.vectors))
        own_action, own_private = trace.actions[self.focal], trace.private_types[self.focal]
        for actions in product(range(g.m), repeat=len(self.opponents)):
            full = [0]*g.n; full[self.focal] = own_action
            for p,a in zip(self.opponents, actions): full[p] = a
            if g.task_id == 'G5':
                highest = max(full)
                win = 1/full.count(highest) if full[self.focal] == highest else 0.0
                target = trace.rewards[self.focal]
                reward_likelihood = (win if np.isclose(target, own_private-own_action) else 0) + (
                    1-win if np.isclose(target,0) else 0)
            else:
                reward_likelihood = float(np.isclose(g.payoff(tuple(full))[self.focal], trace.rewards[self.focal]))
            if reward_likelihood:
                for j,row in enumerate(self.vectors):
                    likelihood[j] += reward_likelihood*np.prod([h.marginal(p,k)[a]
                                                               for p,k,a in zip(self.opponents,row,actions)])
        return likelihood

    def _kuhn_likelihood(self, trace):
        g, h = self.game, self.hierarchy
        values = np.zeros(len(self.vectors))
        own = trace.private_types[self.focal]
        for cards in g.deals:
            if cards[self.focal] != own: continue
            if any(cards[p] != trace.private_types[p] for p in trace.revealed_players): continue
            for j,row in enumerate(self.vectors):
                levels = dict(zip(self.opponents,row)); likelihood = 1.0
                for t,a in enumerate(trace.actions):
                    prefix = trace.actions[:t]; p = g.current_player(prefix)
                    if p != self.focal:
                        likelihood *= h.policy(p,levels[p],cards[p],prefix)[a]
                # A terminal reward is also observed (and is consistent with public showdown).
                if np.isclose(g.returns(KuhnState(cards,trace.actions))[self.focal],trace.rewards[self.focal]):
                    values[j] += likelihood
        return values

    def disclose(self, disclosed, condition):
        for p, stated in disclosed.items():
            if p not in self.opponents or not 0 <= stated < self.k:
                raise ValueError('Invalid disclosed opponent type')
            col = self.opponents.index(p)
            matching = np.array([row[col] == stated for row in self.vectors])
            if condition in ('known_type','partial_type'):
                likelihood = matching.astype(float)
            elif condition == 'conflicting_label':
                reliability = self.protocol.label_reliability
                likelihood = np.where(matching,reliability,(1-reliability)/(self.k-1)) if self.k>1 else np.ones(len(matching))
            else:
                raise ValueError('History-only conditions cannot disclose levels')
            self.q = normalize(self.q*likelihood)

    def marginal_levels(self, player):
        axis = self.opponents.index(player)
        return np.bincount([v[axis] for v in self.vectors],weights=self.q,minlength=self.k)

    def static_action_marginals(self):
        return {p: sum(weight*self.hierarchy.marginal(p,k)
                       for k,weight in enumerate(self.marginal_levels(p))) for p in self.opponents}

    def static_joint_actions(self):
        """Joint action tensor; mixing products is not product of mixed marginals."""
        g = self.game
        result = np.zeros((g.m,)*len(self.opponents))
        for weight,row in zip(self.q,self.vectors):
            if weight <= 0: continue
            term = np.array(weight)
            for p,k in zip(self.opponents,row):
                term = np.multiply.outer(term,self.hierarchy.marginal(p,k))
            result += term
        return result

    def static_action_values(self, private):
        values = np.moveaxis(self.game.utility_tensor(self.focal, private),self.focal,0)
        return (values.reshape(self.game.m,-1) @ self.static_joint_actions().ravel())

    def kuhn_solver(self):
        return KuhnSolver(self.hierarchy,self.focal,self.q)


def sample_next_levels(levels, focal, protocol, rng):
    result = list(levels)
    if rng.random() < protocol.change_probability:
        p = int(rng.choice([p for p in range(len(levels)) if p != focal]))
        candidates = [k for k in range(len(protocol.level_prior)) if k != levels[p]]
        result[p] = int(rng.choice(candidates))
    return tuple(result)


def filter_belief(hierarchy,focal,protocol,traces,round_index):
    """Filter a visible history window, advancing through unobserved rounds."""
    if type(round_index) is not int or round_index<0: raise ValueError('Invalid current round')
    belief=TypeBelief(hierarchy,focal,protocol)
    next_round=0
    for trace in traces:
        if not next_round<=trace.round_index<round_index: raise ValueError('History rounds are not chronological')
        for _ in range(trace.round_index-next_round): belief.transition()
        belief.observe(trace);belief.transition();next_round=trace.round_index+1
    for _ in range(round_index-next_round): belief.transition()
    return belief
