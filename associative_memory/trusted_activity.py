"""Opt-in adaptive receipt trust. A proposed task never becomes its own feedback."""
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import activity_router as ar, receipt_trust as trust, session_context as ctx
from . import return_receipts as rr, return_policy as rp
from .activity_memory import ActivityMemory

CONFIG = Path(__file__).resolve().parents[1]/'configs/receipt-trust.json'
DIGEST = '2cc79bf9873111aff2ad69658c460e0f913077e98c14c9d36fa0a64f7b9d7512'


@dataclass(frozen=True)
class DecisionTrace:
    owner: str
    project: str
    when: int
    cue_digest: str
    decision: trust.Decision
    weight: float


class TrustRouter:
    def __init__(self):
        raw = CONFIG.read_bytes()
        if sha256(raw).hexdigest()!=DIGEST:
            raise ValueError('Unexpected trust policy')
        self.gate = json.loads(raw)['policy']
        self.arrival = ar.ActivityRouter(completion_feed=False).policy
        self.receipt = ar.ActivityRouter(completion_feed=True).policy

    def forecast(self, observations, when, channel, tokens, history):
        engine = ctx.ContextRecall()
        recent = list(observations)[-128:]
        for visit,_ in recent:
            engine.observe(visit)
        roster,x = engine.design(when,channel,tokens)
        if len(roster)<2:
            return ar.Forecast((),0.,roster[0] if roster else '',0.,'online'),None,None
        active = [rr.Activity(v.when,v.task,v.channel,end) for v,end in recent
                  if v.task in roster and when-v.when<=30*ctx.sr.DAY]
        clock = rr.describe(active,roster,when,channel)
        sizes = np.array([len(roster)])
        def predict(x,policy):
            raw = rp.raw_predictions(x,sizes,policy['pack'])
            # Reproduce the transport precision of the frozen score interface.
            return tuple(v.astype('f4').astype(float) for v in rp.masses(raw,sizes,policy['settings']))
        p,a = predict(x,self.arrival)
        q,b = predict(np.column_stack([x,clock]),self.receipt)
        present = trust.present(x,clock.astype(float),sizes,p,q,a,b)
        signals = np.column_stack([present,[history.signals(channel)]])
        w = trust.weight(signals,self.gate)
        mass,known = trust.combine(sizes,p,q,a,b,w)
        ranking = tuple(sorted(zip(roster,mass.tolist(),strict=True),key=lambda r:-r[1]))
        forecast = ar.Forecast(ranking,float(known[0]),roster[0],float(known[0])*ranking[0][1],'online')
        return forecast, trust.Decision(tuple(roster),tuple(p.tolist()),tuple(q.tolist()),channel), float(w[0])


class ReliableActivityMemory(ActivityMemory):
    """Persist only feedback on prior, independently recorded selections."""
    def __init__(self,journal):
        super().__init__(journal,completion_feed=True)
        self.trust_router = TrustRouter()
        with journal.db:
            journal.db.execute("""CREATE TABLE IF NOT EXISTS activity_feedback(
                seq INTEGER PRIMARY KEY,owner TEXT,project TEXT,visit TEXT,tick INTEGER,
                channel TEXT,gain REAL,change INTEGER,UNIQUE(owner,project,visit))""")
            journal.db.execute("""CREATE INDEX IF NOT EXISTS feedback_time
                ON activity_feedback(owner,project,tick,seq)""")

    def _history(self,project,when):
        state = trust.TrustHistory()
        for channel,gain,change in self.journal.db.execute(
            'SELECT channel,gain,change FROM activity_feedback WHERE owner=? AND project=? '
            'AND tick<? ORDER BY tick,seq',(self.journal.owner,project,when)):
            state.update((channel,gain,change))
        return state

    def suggest_with_trace(self, request, *, channel, threshold=.8):
        parent = self
        project = request['project']
        class Route:
            trace = None

            def forecast(self, visits, tick, view, words):
                state = parent._history(project,tick)
                forecast,decision,weight = parent.trust_router.forecast(visits,tick,view,words,state)
                if decision is not None:
                    cue_digest = sha256(json.dumps(words).encode()).hexdigest()
                    self.trace = DecisionTrace(parent.journal.owner,project,tick,cue_digest,decision,weight)
                return forecast

        scoped = copy(self)
        scoped.router = Route()
        proposal = ActivityMemory.suggest(scoped,request,channel=channel,threshold=threshold)
        return proposal,scoped.router.trace

    def suggest(self, request, *, channel, threshold=.8):
        return self.suggest_with_trace(request,channel=channel,threshold=threshold)[0]

    def learn(self, trace, *, visit, received_at):
        """Join an actual logged visit to this request. A task ID cannot be supplied here."""
        j = self.journal
        j._tick(received_at)
        if not isinstance(trace,DecisionTrace) or trace.owner!=j.owner or received_at<trace.when:
            raise ValueError('Invalid feedback scope or time')
        key = trace.owner,trace.project,j._identity(visit)
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            row = j.db.execute('SELECT tick,channel,task,tokens FROM activity_visits WHERE '
                               'owner=? AND project=? AND id=?',key).fetchone()
            if (row is None or row[0]!=trace.when or row[1]!=trace.decision.channel
                    or sha256(row[3].encode()).hexdigest()!=trace.cue_digest):
                raise ValueError('No matching observed choice')
            value = trace.decision.outcome(row[2])
            if value is None:
                return False
            old = j.db.execute('SELECT tick,channel,gain,change FROM activity_feedback WHERE '
                               'owner=? AND project=? AND visit=?',key).fetchone()
            payload = (received_at,*value)
            if old is not None:
                if tuple(old)!=payload:
                    raise ValueError('Conflicting feedback')
                return False
            j.db.execute('INSERT INTO activity_feedback(owner,project,visit,tick,channel,gain,change) '
                         'VALUES (?,?,?,?,?,?,?)',(*key,*payload))
            return True
