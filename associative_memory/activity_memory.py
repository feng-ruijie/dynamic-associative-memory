"""Read-only suggestions from a TaskJournal plus scoped, confirmed session metadata."""
from dataclasses import dataclass
import json
import os

from . import task_resume
from .activity_router import ActivityRouter, Forecast
from .session_recall import Visit, DAY
from .session_router import SessionMemory


@dataclass(frozen=True)
class ActivitySuggestion:
    plan: dict
    reason: str
    forecast: Forecast | None
    supporting_visits: tuple
    state_events: tuple


class ActivityMemory:
    """Opt-in. A completion acknowledgement is distinct from a successful outcome.

    Pass completion_feed=False for clients without acknowledgement events.
    No suggestion updates visit history or starts a job. Times are milliseconds.
    """
    def __init__(self, journal, *, completion_feed):
        self.journal = journal
        self.router = ActivityRouter(completion_feed=completion_feed)
        self.completion_feed = completion_feed
        with journal.db:
            journal.db.execute("""CREATE TABLE IF NOT EXISTS activity_spaces(
                owner TEXT, project TEXT, salt BLOB NOT NULL, PRIMARY KEY(owner,project))""")
            journal.db.execute("""CREATE TABLE IF NOT EXISTS activity_visits(
                seq INTEGER PRIMARY KEY, owner TEXT NOT NULL, project TEXT NOT NULL,
                id TEXT NOT NULL, tick INTEGER NOT NULL, task TEXT NOT NULL,
                channel TEXT NOT NULL, tokens TEXT NOT NULL, ack INTEGER,
                UNIQUE(owner,project,id))""")
            journal.db.execute("""CREATE INDEX IF NOT EXISTS activity_prefix
                ON activity_visits(owner,project,tick,seq)""")

    def observe(self, project, *, visit, when, task, channel, text=None):
        """Append an observed user selection. Unavailable text is an empty tuple."""
        j = self.journal
        for key in (project,visit,task,channel):
            j._identity(key)
        j._tick(when)
        if text is not None and not isinstance(text,str):
            raise ValueError('Expected text or None')
        scope = j.owner, project
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            j.db.execute('INSERT OR IGNORE INTO activity_spaces VALUES (?,?,?)',(*scope,os.urandom(16)))
            salt = j.db.execute('SELECT salt FROM activity_spaces WHERE owner=? AND project=?',scope).fetchone()[0]
            tokens = SessionMemory._encode(text or '',salt)
            values = when,task,channel,json.dumps(tokens)
            prior = j.db.execute('SELECT tick,task,channel,tokens FROM activity_visits '
                          'WHERE owner=? AND project=? AND id=?',(*scope,visit)).fetchone()
            if prior is not None:
                if tuple(prior)!=values:
                    raise ValueError('Conflicting visit')
                return False
            valid,_,_ = task_resume._replay(j.history(project,before=when+1),project)
            if task not in valid:
                raise ValueError('Unknown task at visit')
            last = j.db.execute('SELECT MAX(tick) FROM activity_visits WHERE owner=? AND project=?',scope).fetchone()[0]
            if last is not None and when < last:
                raise ValueError('Visit sequence is append only')
            j.db.execute('INSERT INTO activity_visits(owner,project,id,tick,task,channel,tokens) '
                         'VALUES (?,?,?,?,?,?,?)',(*scope,visit,*values))
            return True

    def acknowledge(self, project, *, visit, received_at):
        """Record when completion became visible, including delayed delivery."""
        if not self.completion_feed:
            raise ValueError('No completion feed configured')
        j = self.journal
        j._tick(received_at)
        key = j.owner,j._identity(project),j._identity(visit)
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            row = j.db.execute('SELECT tick,ack FROM activity_visits WHERE owner=? AND project=? AND id=?',key).fetchone()
            if row is None or received_at < row[0]:
                raise ValueError('Unknown or future visit')
            if row[1] is not None:
                if row[1]!=received_at:
                    raise ValueError('Conflicting acknowledgement')
                return False
            j.db.execute('UPDATE activity_visits SET ack=? WHERE owner=? AND project=? AND id=?',(received_at,*key))
            return True

    def suggest(self, request, *, channel, threshold=.8):
        """Use an explicit intent, then defer to task state or ask on weak support."""
        if not 0<=threshold<=1:
            raise ValueError('Invalid threshold')
        j = self.journal
        project = j._identity(request['project'])
        j._identity(channel)
        when = j._tick(request['time'])
        if request['intent'] not in ('repeat','inspect_failure'):
            raise ValueError('Unsupported intent')
        if j.db.in_transaction:
            raise ValueError('Need a committed journal snapshot')
        scope = j.owner, project
        with j.db:
            j.db.execute('BEGIN')
            events = j.history(project,before=when)
            tasks,pinned,_ = task_resume._replay(events,project)
            safe,basis = task_resume.plan(events,request,policy='ask')
            def state(task):
                return tuple(e['id'] for e in events if e['task']==task)
            if request.get('task') is not None or pinned or len(tasks)<=1:
                return ActivitySuggestion(safe,basis,None,(),state(safe.get('task')))
            salt = j.db.execute('SELECT salt FROM activity_spaces WHERE owner=? AND project=?',scope).fetchone()
            if not salt:
                return ActivitySuggestion(safe,'no_history',None,(),())
            rows = j.db.execute('SELECT id,tick,task,channel,tokens,CASE WHEN ack<? THEN ack END '
                'FROM activity_visits WHERE owner=? AND project=? AND tick<? AND tick>=? '
                'ORDER BY tick DESC,seq DESC LIMIT 128',(when,*scope,when,when-30*DAY)).fetchall()
        words = SessionMemory._encode(request.get('text') or '',salt[0])
        visits = [(Visit(tick,task,view,tuple(json.loads(tokens))),ack)
                  for _,tick,task,view,tokens,ack in reversed(rows) if task in tasks]
        forecast = self.router.forecast(visits,when,channel,words)
        chosen = forecast.pick(threshold=threshold)
        if not words or chosen is None:
            reason = 'insufficient_input' if not words or not forecast.ranking else 'uncertain'
            return ActivitySuggestion(safe,reason,forecast,(),())
        picked,_ = task_resume.plan(events,dict(request,task=chosen),policy='ask')
        evidence = tuple(row[0] for row in reversed(rows) if row[2]==chosen)
        return ActivitySuggestion(picked,'activity',forecast,evidence,state(chosen))
