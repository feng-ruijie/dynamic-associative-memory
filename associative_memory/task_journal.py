"""Append-only local task history. A recommendation never launches a tool."""
from __future__ import annotations

from dataclasses import dataclass
import json
import sqlite3

from . import preference, task_resume


@dataclass(frozen=True)
class Suggestion:
    plan: dict
    basis: str
    cue_events: tuple[str, ...]
    state_events: tuple[str, ...]
    probabilities: dict | None


class TaskJournal:
    """Use one owner per journal handle. Project IDs and views are trusted UI signals.

    Accept only sanitized application events; never record login data, secrets or
    unreviewed transcript text. A record ID is stable across retries. Timestamps
    are nonnegative integer application ticks, with insertion order as tie-break.
    """

    def __init__(self, path, owner):
        self.owner = self._identity(owner)
        self.db = sqlite3.connect(path, timeout=20)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS task_history (
                sequence INTEGER PRIMARY KEY,
                owner TEXT NOT NULL, project TEXT NOT NULL,
                event TEXT NOT NULL, tick INTEGER NOT NULL, data TEXT NOT NULL,
                UNIQUE (owner, project, event))
        """)
        self.db.execute("""CREATE INDEX IF NOT EXISTS task_history_lookup
                        ON task_history(owner,project,tick,sequence)""")
        self.db.commit()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    @staticmethod
    def _identity(s):
        if not isinstance(s, str) or not s.strip():
            raise ValueError('A nonempty identity is required')
        return s

    @staticmethod
    def _tick(t):
        if type(t) is not int or t<0:
            raise ValueError('Expected a nonnegative integer time')
        return t

    def history(self, project, *, before=None):
        query='SELECT data FROM task_history WHERE owner=? AND project=?'
        args=(self.owner, self._identity(project))
        if before is not None:
            query+=' AND tick<?'
            args+=(self._tick(before),)
        return [json.loads(x[0]) for x in self.db.execute(query+' ORDER BY tick,sequence',args)]

    def record(self, event):
        return bool(self.record_batch([event]))

    def record_batch(self, events):
        """Atomically insert new events, rejecting conflicting IDs and stale writes."""
        inserted=0
        touched=set()
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            for item in events:
                project=self._identity(item['project'])
                key=self._identity(item['id'])
                self._identity(item['task'])
                tick=self._tick(item['time'])
                event=json.dumps(item, ensure_ascii=False, allow_nan=False, sort_keys=True)
                old=self.db.execute('SELECT data FROM task_history WHERE owner=? AND project=? AND event=?',
                                    (self.owner,project,key)).fetchone()
                if old is not None:
                    if old[0]!=event:
                        raise ValueError('Conflicting event ID')
                    continue
                prev=self.db.execute('SELECT MAX(tick) FROM task_history WHERE owner=? AND project=?',
                                     (self.owner,project)).fetchone()[0]
                if prev is not None and tick<prev:
                    raise ValueError('Stale event')
                if item['kind']=='run':
                    self._identity(item['run_id'])
                    if any(type(item.get(k,False)) is not bool for k in ('accepted','once','consumes_next')):
                        raise ValueError('Run flags must be booleans')
                    if item['status']=='failed':
                        self._identity(item['error'])
                self.db.execute('INSERT INTO task_history(owner,project,event,tick,data) VALUES (?,?,?,?,?)',
                                (self.owner,project,key,tick,event))
                inserted+=1
                touched.add(project)
            for project in touched:
                try:
                    task_resume._replay(self.history(project),project)
                except (KeyError,TypeError) as exc:
                    raise ValueError('Missing task or invalid event') from exc
        return inserted

    def suggest(self, request, *, policy='association', wrong_cost=5., clarify_cost=1.):
        """An empty/ambiguous cue leaves a choice, never a default executable command."""
        project=request['project']
        events=self.history(project,before=request['time'])
        if request.get('intent') not in ('repeat','inspect_failure'):
            raise ValueError('Unsupported intent')
        if policy=='adaptive':
            decision,forecast=preference.propose(events,request,wrong_cost=wrong_cost,clarify_cost=clarify_cost)
            basis,distribution=forecast.basis,forecast.probabilities
        else:
            decision,basis=task_resume.plan(events,request,policy=policy)
            distribution=None
        task=decision.get('task')
        view=request.get('active_view')
        cues=tuple(e['id'] for e in events if view and e.get('view')==view and e['kind']=='run'
                   and e['status']=='ok' and e.get('accepted') and not e.get('once'))
        state=tuple(e['id'] for e in events if e['task']==task)
        return Suggestion(decision,basis,cues,state,distribution)
