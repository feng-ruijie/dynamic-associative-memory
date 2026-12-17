"""Opt-in episode routing on observed history. A returned plan is never executed."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b, sha256
from pathlib import Path
import json
import math
import os
import re
import unicodedata
import numpy as np

from . import session_recall as sr
from . import task_resume

POLICY=Path(__file__).resolve().parents[1]/'configs/session-return.json'
POLICY_HASH='c9f604fdf668f76d13db965267b1f138dd5326bbc14b53c985d87ae3660870cc'


def tokenize(text):
    """Use the same representation and truncation as the development features."""
    normalized=unicodedata.normalize('NFKC',text).casefold()
    normalized=re.sub(r'https?://\S+|@\S+|#\d+|\b[0-9a-f]{7,}\b|\b[^\s@]+@[^\s@]+\b|[0-9]+',' ',normalized)
    return re.findall(r'[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+',normalized)[:96]


class SessionRouter:
    """Portable copy of the frozen ranker. Raw scores are not calibrated probabilities."""
    def __init__(self):
        raw=POLICY.read_bytes()
        if sha256(raw).hexdigest()!=POLICY_HASH:
            raise ValueError('Unexpected session-return model')
        model=json.loads(raw)
        if model['features']!=list(sr.ALL) or model['schema_version']!=1:
            raise ValueError('Session model feature mismatch')
        self.forest=model['head']['params']

    def rank(self, features):
        if not features:
            return []
        # Reproduce the float32 matrix boundary of the held-out run.
        x=sr.matrix(features).astype(np.float32).astype(float)
        if not np.isfinite(x).all():
            raise ValueError('Invalid features')
        inputs=np.column_stack([x,x-x.max(axis=0),x-x.mean(axis=0)])
        scores=[]
        for name,row in zip(features,inputs,strict=True):
            score=self.forest['bias']
            for tree in self.forest['trees']:
                i=0
                while True:
                    col,cut,l,r,value,leaf=tree[i]
                    if leaf:
                        score+=value
                        break
                    i=l if row[col]<=cut else r
            scores.append((name,score))
        return sorted(scores,key=lambda z:-z[1])


@dataclass(frozen=True)
class RoutedPlan:
    plan: dict
    ranking: tuple[tuple[str,float],...]
    reason: str
    cue_events: tuple[str,...]
    state_events: tuple[str,...]


class SessionMemory:
    """Connect workspace visits to TaskJournal. Timestamps here are milliseconds.

    Supply only observed user choices as feedback. Visit tokens are hashed per
    owner/project to avoid storing prompt text. These hashes are not encryption.
    Only use sanitized input. Scope, channel and task IDs come from the client.
    """
    def __init__(self,journal):
        self.journal=journal
        self.router=SessionRouter()
        with journal.db:
            journal.db.execute("""CREATE TABLE IF NOT EXISTS cue_spaces (
                owner TEXT NOT NULL, project TEXT NOT NULL, salt BLOB NOT NULL,
                PRIMARY KEY(owner,project))""")
            journal.db.execute("""CREATE TABLE IF NOT EXISTS cue_visits (
                seq INTEGER PRIMARY KEY, owner TEXT NOT NULL, project TEXT NOT NULL,
                id TEXT NOT NULL, tick INTEGER NOT NULL, task TEXT NOT NULL,
                channel TEXT NOT NULL, tokens TEXT NOT NULL,
                UNIQUE(owner,project,id))""")
            journal.db.execute("""CREATE INDEX IF NOT EXISTS cue_history
                ON cue_visits(owner,project,tick,seq)""")

    @staticmethod
    def _encode(text,salt):
        return tuple(blake2b(t.encode(),digest_size=8,key=salt).hexdigest() for t in tokenize(text))

    def observe(self,project,*,visit,when,task,channel,text):
        """Append one known choice, once. This is never called from suggest()."""
        j=self.journal
        for value in (project,visit,task,channel):
            j._identity(value)
        j._tick(when)
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            scope=j.owner,project
            j.db.execute('INSERT OR IGNORE INTO cue_spaces VALUES (?,?,?)',(*scope,os.urandom(16)))
            salt=j.db.execute('SELECT salt FROM cue_spaces WHERE owner=? AND project=?',scope).fetchone()[0]
            tokens=self._encode(text,salt)
            if not tokens:
                raise ValueError('No terms after masking')
            payload=(when,task,channel,json.dumps(tokens))
            prior=j.db.execute('SELECT tick,task,channel,tokens FROM cue_visits '
                               'WHERE owner=? AND project=? AND id=?',(*scope,visit)).fetchone()
            if prior is not None:
                if tuple(prior)!=payload:
                    raise ValueError('Visit ID collision')
                return False
            live,_,_=task_resume._replay(j.history(project,before=when+1),project)
            if task not in live:
                raise ValueError('Unknown or cancelled task at visit time')
            last=j.db.execute('SELECT MAX(tick) FROM cue_visits WHERE owner=? AND project=?',scope).fetchone()[0]
            if last is not None and when<last:
                raise ValueError('Out-of-order visit')
            j.db.execute('INSERT INTO cue_visits(owner,project,id,tick,task,channel,tokens) '
                         'VALUES (?,?,?,?,?,?,?)',(*scope,visit,*payload))
            return True

    def suggest(self,request,*,channel,minimum_margin):
        """Use only past visits. Explicit intent and state override learned associations.

        Minimum margin is supplied by the caller in ranking score units. It
        should be calibrated in the deployment domain before autonomous use.
        """
        if not math.isfinite(minimum_margin) or minimum_margin<0:
            raise ValueError('A nonnegative decision margin is required')
        j=self.journal
        j._identity(channel)
        project=request['project']
        when=j._tick(request['time'])
        if request['intent'] not in ('repeat','inspect_failure'):
            raise ValueError('Unsupported intent')
        if j.db.in_transaction:
            raise ValueError('Use a committed journal snapshot')
        with j.db:
            j.db.execute('BEGIN')
            events=j.history(project,before=when)
            tasks,pinned,_=task_resume._replay(events,project)
            fallback,basis=task_resume.plan(events,request,policy='ask')
            explicit=request.get('task') is not None or pinned or len(tasks)<=1
            def evidence(k):
                return tuple(e['id'] for e in events if e['task']==k)
            if explicit:
                return RoutedPlan(fallback,(),basis,(),evidence(fallback.get('task')))
            scope=j.owner,project
            found=j.db.execute('SELECT salt FROM cue_spaces WHERE owner=? AND project=?',scope).fetchone()
            if not found:
                return RoutedPlan(fallback,(),'no_history',(),())
            tokens=self._encode(request['text'],found[0])
            visits=j.db.execute('SELECT id,tick,task,channel,tokens FROM cue_visits '
                       'WHERE owner=? AND project=? AND tick<? AND tick>=? '
                       'ORDER BY tick DESC,seq DESC LIMIT 128',(*scope,when,when-30*sr.DAY)).fetchall()
        model=sr.SessionRecall()
        for _,tick,key,view,words in reversed(visits):
            if key in tasks:
                model.observe(sr.Visit(tick,key,view,tuple(json.loads(words))))
        features=model.features(when,channel,tokens)
        ranked=tuple(self.router.rank(features))
        if not tokens or len(ranked)<2:
            return RoutedPlan(fallback,ranked,'insufficient_history',(),())
        leader,score=ranked[0]
        supporting=tuple(r[0] for r in reversed(visits) if r[2]==leader)
        if score-ranked[1][1]<=minimum_margin:
            return RoutedPlan(fallback,ranked,'uncertain',supporting,())
        picked,_=task_resume.plan(events,dict(request,task=leader),policy='ask')
        return RoutedPlan(picked,ranked,'learned',supporting,evidence(leader))
