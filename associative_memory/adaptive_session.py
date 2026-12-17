"""Opt-in adaptive routing for SessionMemory. Never executes a proposed action."""
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
import json
import math

import numpy as np

from . import adaptive, session_recall as sr
from .session_router import POLICY, SessionMemory, SessionRouter

CONFIG = POLICY.with_name('adaptive-session.json')
DIGEST = '4e18ad85b409091a8c7b7bce0786ee49995786b08276610631c75d3c068e3505'


@dataclass(frozen=True)
class AssociationTrace:
    """Expert order is adaptive.EXPERTS. Votes are per-task masses before weighting."""
    ranking: tuple[tuple[str, float], ...]
    weights: tuple[tuple[str, float], ...]
    votes: tuple[tuple[str, tuple[float, ...]], ...]


class AdaptiveSessionRouter:
    def __init__(self, base=None):
        raw = CONFIG.read_bytes()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError('Unexpected adaptive session model')
        data = json.loads(raw)
        if data['schema'] != 1 or data['columns'] != list(sr.ALL):
            raise ValueError('Adaptive model feature mismatch')
        self.policy = data['policy']
        freq = data['frequency']
        self.forests = {'frequency': (freq['columns'], freq['params']),
                        'dynamic': (len(sr.ALL), (base or SessionRouter()).forest),
                        'return': (len(sr.ALL), data['older'])}

    def explain(self, features):
        if len(features) < 2:
            return AssociationTrace(tuple((k, 0.) for k in features), (), ())
        # Stable order for tied comparisons even if the caller shuffled a mapping.
        ordered = dict(sorted(features.items(), key=lambda item: -item[1]['position']))
        scores, weights, votes = adaptive.predict(sr.matrix(ordered), [len(ordered)],
                                                 sr.ALL, self.forests, self.policy)
        ranking = sorted(((task, math.log(max(float(s), 1e-300)))
                          for task, s in zip(ordered, scores, strict=True)), key=lambda r: -r[1])
        return AssociationTrace(tuple(ranking), tuple(zip(adaptive.EXPERTS, weights[0].tolist(), strict=True)),
                                tuple((task, tuple(row)) for task, row in zip(ordered, votes.tolist(), strict=True)))

    def rank(self, features):
        return list(self.explain(features).ranking)


class AdaptiveSessionMemory(SessionMemory):
    """Same journal and feedback contract. Margin is a log ratio of mixture masses."""
    def __init__(self, journal):
        super().__init__(journal)
        self.router = AdaptiveSessionRouter(self.router)

    def suggest_with_trace(self, request, *, channel, minimum_margin):
        """Return (RoutedPlan, AssociationTrace or None), without keeping a last query."""
        router = self.router

        class Recorder:
            trace = None

            def rank(self, features):
                self.trace = router.explain(features)
                return self.trace.ranking

        # Use the exact parent decision path, including explicit task and safety checks.
        scoped = copy(self)
        scoped.router = Recorder()
        plan = scoped.suggest(request, channel=channel, minimum_margin=minimum_margin)
        return plan, scoped.router.trace
