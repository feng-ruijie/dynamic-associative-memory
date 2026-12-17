"""Optional, non-executing context selection with the journal's existing state rules."""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import json

from . import binding_confidence as bc, task_resume

MODEL = Path(__file__).resolve().parents[1]/'configs/binding-confidence.json'
MODEL_SHA = '4ca81e9ab551beee9d12cf92072f76e2bbd32ccccd03694dcdadd3ecdc388d87'


@dataclass(frozen=True)
class Recommendation:
    plan: dict
    reason: str
    confidence: float | None
    scores: dict
    cue_events: tuple
    state_events: tuple


class ContextPlanner:
    """Consume confirmed receipts only. Confidence calibration is simulation-specific.

    Expects pre-parsed repeat or inspect_failure intent. No text completion, no
    polling, and no implicit collection of user actions. Use task IDs as opaque
    keys and pass view/context from the client, not from a predicted answer.
    """
    def __init__(self,journal):
        raw = MODEL.read_bytes()
        if sha256(raw).hexdigest()!=MODEL_SHA:
            raise ValueError('Unexpected context policy')
        self.model = json.loads(raw)
        self.journal = journal

    def suggest(self,request,*,wrong_cost=5.,ask_cost=1.):
        j = self.journal
        if j.db.in_transaction:
            raise ValueError('Use committed history')
        project = j._identity(request['project'])
        tick = j._tick(request['time'])
        events = j.history(project,before=tick)
        tasks,pin,accepted = task_resume._replay(events,project)
        fallback,reason = task_resume.plan(events,request,policy='ask')
        def state(key):
            return tuple(r['id'] for r in events if r['task']==key)
        if request.get('task') is not None or pin or len(tasks)<=1:
            return Recommendation(fallback,reason,None,{},(),state(fallback.get('task')))
        v,c = request.get('active_view'),request.get('context')
        for key in v,c:
            if key is not None:
                j._identity(key)
        valid = [r for r in accepted if r['task'] in tasks]
        if not valid or not (v or c):
            return Recommendation(fallback,'no_evidence',None,{},(),())
        estimate = bc.select(tasks,valid,v,c,self.model,wrong_cost=wrong_cost,ask_cost=ask_cost)
        cues = tuple(r['id'] for r in valid if (v and r.get('view')==v) or (c and r.get('context')==c))
        choice = estimate.task
        proposal = fallback
        if choice:
            proposal,_ = task_resume.plan(events,dict(request,task=choice),policy='ask')
        return Recommendation(proposal,estimate.reason,estimate.confidence,estimate.scores,cues,state(choice))
