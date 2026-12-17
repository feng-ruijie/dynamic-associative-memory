"""Estimate query-dependent associations from prior retrieval sets, without an LLM."""
from collections import Counter, defaultdict
from math import sqrt

import numpy as np

if __package__:
    from .cocitation import validate_history
else:
    from cocitation import validate_history


class ExposureHistory:
    """Subtract expected overlap with popular records from observed co-selection.

    Each historical prompt has one vote per shown document. Only the current
    seeds are joined to those votes, so no persistent all-pairs graph is needed.
    """
    def __init__(self, events, encoder, retention=.98):
        self.events = tuple(events)
        validate_history(self.events)
        if not 0 < retention <= 1:
            raise ValueError('Invalid retention')
        self.retention = retention
        self.encoder = encoder
        self.frequency = Counter(mid for e in self.events for mid in e.shown)
        if self.events:
            self.vectors = np.stack([encoder.encode(e.query) for e in self.events])

    def activate(self, namespace, query, seeds):
        """Return corrected and uncorrected propagation from the same history."""
        n = len(self.events)
        if not n:
            return {}, {}
        if namespace != self.events[0].namespace:
            raise ValueError('Cannot retrieve another dialogue')
        similarities = self.vectors @ self.encoder.encode(query)
        if not np.isfinite(similarities).all():
            raise ValueError('Invalid query similarity')
        center = max(0., float(np.median(similarities)))
        scale = max(.025, float(np.std(similarities)))
        joint = defaultdict(Counter)
        mass = Counter()
        for i, (e, sim) in enumerate(zip(self.events, similarities, strict=True)):
            w = min(1., (float(sim)-center) / (2*scale)) * self.retention**(n-i-1)
            if w <= 0:
                continue
            for a in seeds.keys() & set(e.shown):
                if seeds[a] <= 0:
                    continue
                mass[a] += w
                for b in e.shown:
                    if b != a:
                        joint[a][b] += w
        excess, raw = {}, {}
        for a, pairs in joint.items():
            for b, observed in pairs.items():
                expected = mass[a] * self.frequency[b] / n
                multiplier = seeds[a] / sqrt((1+self.frequency[a]) * (1+self.frequency[b]))
                raw[b] = max(raw.get(b, 0.), observed * multiplier)
                if observed > expected:
                    excess[b] = max(excess.get(b, 0.), (observed-expected) * multiplier)
        return excess, raw
