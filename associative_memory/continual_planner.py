"""Context planner using confirmed activity, with optional per-workspace calibration."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import json

from . import binding_confidence as bc, task_resume
from .confirmation import ConfirmationHistory
from .context_planner import MODEL as PRIOR
from .session_recall import DAY

MODEL = PRIOR.with_name('continual-context.json')
MODEL_HASH = '9f1fb5b3549326c6a6eef76db4eaa102be8830edac0de2cdf1b89f6eae605cf2'


@dataclass(frozen=True)
class ForecastTicket:
    owner: str
    project: str
    when: int
    view: str | None
    context: str | None
    predicted: str
    roster: tuple
    confidence: float


@dataclass(frozen=True)
class Proposal:
    plan: dict
    reason: str
    confidence: float | None
    ticket: ForecastTicket | None
    support: tuple[str, ...]


class ContinualPlanner:
    """Propose a next step. Never invoke a tool or register the proposal as a choice.

    The caller supplies an already recognized intent. The optional correction
    learns only from separately logged accepted runs, including after a question.
    Client timestamps are epoch milliseconds. Updates take effect next UTC day.
    """
    def __init__(self, journal, *, calibrate=False):
        data = MODEL.read_bytes()
        if sha256(data).hexdigest()!=MODEL_HASH:
            raise ValueError('Unexpected association model')
        self.model = json.loads(data)
        self.journal = journal
        self.calibrate = calibrate
        if calibrate:
            with journal.db:
                journal.db.execute("""CREATE TABLE IF NOT EXISTS choice_calibration(
                        owner TEXT, project TEXT, event TEXT, decision INTEGER,
                        day INTEGER, predicted TEXT, observed TEXT, confidence REAL,
                        PRIMARY KEY(owner,project,event), UNIQUE(owner,project,decision))""")

    def _estimate(self,project,tick,value):
        if not self.calibrate:
            return value
        j = self.journal
        tracker = ConfirmationHistory()
        for day,forecast,actual,p in j.db.execute(
                'SELECT day,predicted,observed,confidence FROM choice_calibration '
                'WHERE owner=? AND project=? AND day<? ORDER BY day,decision',
                (j.owner,project,tick//DAY)):
            tracker.confirm(day,p,predicted=forecast,observed=actual)
        return tracker.confidence(tick//DAY,value)

    def suggest(self,request,*,wrong_cost=5.,ask_cost=1.):
        if not (isfinite(wrong_cost) and wrong_cost>0 and isfinite(ask_cost) and ask_cost>=0):
            raise ValueError('Invalid decision costs')
        j = self.journal
        project,when = j._identity(request['project']),j._tick(request['time'])
        view,context = request.get('active_view'),request.get('context')
        for cue in (view,context):
            if cue is not None:
                j._identity(cue)
        if j.db.in_transaction:
            raise ValueError('Use a committed snapshot')
        with j.db:
            j.db.execute('BEGIN')
            history = j.history(project,before=when)
            tasks,pin,used = task_resume._replay(history,project)
            safe,reason = task_resume.plan(history,request,policy='ask')
            if request.get('task') is not None or pin or len(tasks)<=1:
                return Proposal(safe,reason,None,None,())
            accepted = [e for e in used if e['task'] in tasks]
            if not accepted or not (view or context):
                return Proposal(safe,'missing_context',None,None,())
            est = bc.select(tasks,accepted,view,context,self.model,
                            wrong_cost=wrong_cost,ask_cost=ask_cost)
            if not est.scores:
                return Proposal(safe,'unseen_context',None,None,())
            winners = [k for k,v in est.scores.items() if v==max(est.scores.values())]
            if len(winners)!=1:
                return Proposal(safe,'tie',None,None,())
            chosen = winners[0]
            confidence = self._estimate(project,when,est.confidence)
        ticket = ForecastTicket(j.owner,project,when,view,context,chosen,tuple(sorted(tasks)),est.confidence)
        relevant = tuple(r['id'] for r in accepted if
                         (view and view==r.get('view')) or (context and context==r.get('context')))
        if (1.-confidence)*wrong_cost>=ask_cost:
            return Proposal(safe,'uncertain',confidence,ticket,relevant)
        action,_ = task_resume.plan(history,dict(request,task=chosen),policy='ask')
        reason = 'associated' if action['action']!='clarify' else 'missing_state'
        return Proposal(action,reason,confidence,ticket,relevant)

    def confirm(self, ticket, *, accepted_event):
        """Calibrate on the first confirmed, non-temporary follow-up, once per decision."""
        j = self.journal
        if not self.calibrate or not isinstance(ticket,ForecastTicket) or ticket.owner!=j.owner:
            raise ValueError('Unrecognized forecast or workspace')
        j._identity(accepted_event)
        scope = j.owner,ticket.project
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            log = j.history(ticket.project)
            first = next((e for e in log if e['time']>=ticket.when and e['kind']=='run'
                    and e['status']=='ok' and e.get('accepted') and not e.get('once')
                    and e.get('view')==ticket.view and e.get('context')==ticket.context),None)
            if not first or first['id']!=accepted_event or first['task'] not in ticket.roster:
                raise ValueError('No matching confirmed run')
            payload = (ticket.when,first['time']//DAY,ticket.predicted,first['task'],ticket.confidence)
            seen = j.db.execute('SELECT decision,day,predicted,observed,confidence FROM choice_calibration '
                                'WHERE owner=? AND project=? AND event=?',(*scope,accepted_event)).fetchone()
            if seen is not None:
                if tuple(seen)!=payload:
                    raise ValueError('Conflicting feedback')
                return False
            j.db.execute('INSERT INTO choice_calibration VALUES (?,?,?,?,?,?,?,?)',
                         (*scope,accepted_event,*payload))
            return True
