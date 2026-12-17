"""Opt-in return policy, supporting either a live acknowledgement feed or no feed."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from . import session_context as ctx, return_receipts as rr, return_policy as rp

CONFIG = Path(__file__).resolve().parents[1]/'configs/return-context.json'
DIGEST = 'b6e1c271369c8b199c1762e5b357a4f2f598f92967de3a83d1c0b11968eb22e8'


@dataclass(frozen=True)
class Forecast:
    ranking: tuple[tuple[str, float], ...]
    known: float
    latest: str
    support: float
    method: str

    def pick(self, *, threshold=.8):
        if not 0 <= threshold <= 1:
            raise ValueError('Use a support threshold between zero and one')
        if self.support <= threshold or not self.ranking:
            return None
        if len(self.ranking)>1 and self.ranking[0][1]-self.ranking[1][1] <= 1.e-12:
            return None
        return self.ranking[0][0]


class ActivityRouter:
    """The caller chooses feed availability independently of which tasks have finished."""
    def __init__(self, *, completion_feed):
        if type(completion_feed) is not bool:
            raise ValueError('Set completion_feed explicitly')
        raw = CONFIG.read_bytes()
        if sha256(raw).hexdigest()!=DIGEST:
            raise ValueError('Unexpected session activity policy')
        data = json.loads(raw)
        if data['columns']!=list(ctx.COLUMNS+rr.STATUS+rr.RESPONSE) or data['schema']!=1:
            raise ValueError('Session activity schema mismatch')
        self.method = 'response' if completion_feed else 'full'
        self.policy = data[self.method]

    def forecast(self, observations, when, channel, tokens):
        """Each observation is (Visit, end or None). Only prior visits in time order."""
        model = ctx.ContextRecall()
        recent = list(observations)[-128:]
        for visit,_ in recent:
            model.observe(visit)
        tasks, x = model.design(when,channel,tokens)
        if len(tasks)<2:
            return Forecast((),0.,tasks[0] if tasks else '',0.,self.method)
        if self.method == 'response':
            active = [rr.Activity(v.when,v.task,v.channel,end) for v,end in recent
                      if v.task in tasks and when-v.when<=30*ctx.sr.DAY]
            x = np.column_stack([x,rr.describe(active,tasks,when,channel)])
        sizes = np.array([len(tasks)])
        raw = rp.raw_predictions(x,sizes,self.policy['pack'])
        mass, known = rp.masses(raw,sizes,self.policy['settings'])
        ranking = tuple(sorted(zip(tasks,mass.tolist(),strict=True),key=lambda item:-item[1]))
        return Forecast(ranking,float(known[0]),tasks[0],float(known[0])*ranking[0][1],self.method)
