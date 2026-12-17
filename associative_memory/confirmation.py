"""Per-workspace online calibration from confirmed outcomes of earlier requests."""
from bisect import bisect_right
from math import isfinite


class ConfirmationHistory:
    """Units are integer days. Do not share instances across users or projects."""
    EDGES = (.6,.75,.85,.95)

    def __init__(self, *, prior=8., retention=.96):
        if not (isfinite(prior) and prior>0. and 0.<retention<=1.):
            raise ValueError('Invalid history settings')
        self.prior = prior
        self.retention = retention
        self.counts = {}
        self.recent_day = -1

    def _before(self, day, probability):
        if type(day) is not int or day<0 or day<self.recent_day or not 0<=probability<=1.:
            raise ValueError('Invalid day or confidence')
        key = bisect_right(self.EDGES,probability)
        tick,successes,total = self.counts.get(key,(day,0.,0.))
        decay = self.retention**(day-tick)
        return key,successes*decay,total*decay

    def confidence(self, day, probability):
        if day==self.recent_day:
            raise ValueError('Make all same-day forecasts before incorporating feedback')
        _,wins,n = self._before(day,probability)
        return (self.prior*probability+wins)/(self.prior+n)

    def confirm(self, day, probability, *, predicted, observed):
        if not predicted or not observed:
            raise ValueError('An observed choice and a prior prediction are required')
        key,wins,n = self._before(day,probability)
        self.counts[key] = (day,wins+int(predicted==observed),n+1.)
        self.recent_day = day
