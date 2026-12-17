"""Owner- and project-scoped append-only events. No command execution."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import json
import sqlite3

from ..scope_memory import Edit
from ..session_recall import DAY

KINDS = frozenset(('register','run','finish','repair','set_default','pin_next','cancel','scope',
                   'choice','fact','forget','resource','retire','link','files','complete_visit'))
CUE_FIELDS = ('view','context','channel')


def identity(value: str) -> str:
    if not isinstance(value,str) or not value.strip() or '\0' in value:
        raise ValueError('Nonempty identity required')
    return value


def tick(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**63-1:
        raise ValueError('Use a nonnegative millisecond timestamp')
    return value


def clean(value):
    """Reject non-JSON or lossy input. Keep exact booleans, integers and strings."""
    if isinstance(value,dict):
        for k,v in value.items():
            identity(k)
            clean(v)
    elif isinstance(value,list):
        for item in value:
            clean(item)
    elif not isinstance(value,(str,int,float,bool,type(None))):
        raise ValueError('Use plain JSON values')
    return value


def canonical(value):
    return json.dumps(clean(value),sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False)


def mapping(value):
    if not isinstance(value,dict):
        raise ValueError('Expected a mapping')
    return value


def unique_names(values):
    if not isinstance(values,list) or len({identity(v) for v in values})!=len(values):
        raise ValueError('Expected a list of distinct names')
    return tuple(values)


@dataclass
class Task:
    key: str
    title: str
    tool: str
    defaults: dict
    roles: tuple[str,...]
    aliases: tuple[str,...]
    sources: list[str]
    phase: str = 'ready'
    last: dict | None = None
    failure: dict | None = None


@dataclass
class Snapshot:
    """One chronological projection. All lookup results are derived from this prefix."""
    project: str
    at: int
    offset: int
    tasks: dict[str,Task] = field(default_factory=dict)
    retired: set[str] = field(default_factory=set)
    pin: str | None = None
    pin_id: str | None = None
    uses: list[dict] = field(default_factory=list)
    directives: list[tuple] = field(default_factory=list)
    resources: dict[str,dict] = field(default_factory=dict)
    links: list[dict] = field(default_factory=list)
    facts: dict[str,dict] = field(default_factory=dict)
    file_events: list[dict] = field(default_factory=list)
    run_ids: set[str] = field(default_factory=set)
    by_id: dict[str,dict] = field(default_factory=dict)
    acknowledgements: dict[str,int] = field(default_factory=dict)

    def day(self,t):
        return (t+self.offset*60000)//DAY

    @property
    def visible(self):
        return {k:v for k,v in self.tasks.items() if k not in self.retired}

    def task(self,key):
        if key not in self.tasks or key in self.retired:
            raise ValueError('Task is not active')
        return self.tasks[key]

    def apply(self,e):
        id_ = identity(e['id'])
        when = tick(e['time'])
        if e['project']!=self.project or when>=self.at or id_ in self.by_id:
            raise ValueError('Invalid event scope, cutoff or duplicate identifier')
        op=e['kind']
        if op not in KINDS:
            raise ValueError('Unsupported event type')
        for name in CUE_FIELDS:
            if e.get(name) is not None:
                identity(e[name])
        for name in ('note','text'):
            if name in e and not isinstance(e[name],str):
                raise ValueError('Text fields must be strings')
        for name in ('accepted','once','consumes_next'):
            if name in e and type(e[name]) is not bool:
                raise ValueError('Use boolean flags')
        if op=='register':
            key=identity(e['task'])
            if key in self.tasks or key in self.resources or key in self.retired:
                raise ValueError('Identity already registered')
            title=identity(e.get('title',key))
            roles=unique_names(e.get('roles',[]))
            config=mapping(e['config']).copy()
            if set(roles)&config.keys():
                raise ValueError('A linked role cannot overwrite an explicit default')
            self.tasks[key]=Task(key,title,identity(e['tool']),config,roles,
                                 unique_names(e.get('aliases',[])),[id_])
        elif op=='scope':
            effect=Edit(e['op'],e.get('scope','none'),e.get('days',0))
            if effect.op=='use':
                raise ValueError('Use a confirmed choice or run for behavioral evidence')
            if effect.op in ('set','window'):
                self.task(identity(e['task']))
            if effect.scope=='page' or effect.op in ('invalid','unclear'):
                identity(e.get('view'))
            self.directives.append((id_,when,e.get('view') or '*',e.get('task'),effect))
        elif op=='fact':
            identity(e['text'])
            self.facts[identity(e['ref'])]=e
        elif op=='forget':
            if self.facts.pop(identity(e['ref']),None) is None:
                raise ValueError('Unknown fact')
        elif op=='resource':
            ref=identity(e['ref'])
            if ref in self.tasks or ref in self.resources or ref in self.retired:
                raise ValueError('Resource identity in use; retire and use a fresh reference')
            identity(e['role'])
            if e.get('value') is None:
                raise ValueError('Resource needs a value')
            identity(e.get('title',ref))
            self.resources[ref]=e
        elif op=='retire':
            ref=identity(e['ref'])
            if self.resources.pop(ref,None) is None:
                raise ValueError('Unknown resource')
            self.retired.add(ref)
        elif op=='link':
            source,dest=identity(e['source']),identity(e['destination'])
            if dest not in self.resources or source==dest:
                raise ValueError('Unknown destination or self-link')
            if source not in self.resources:
                task=self.task(source)
                if not task.roles or self.resources[dest]['role']!=task.roles[0]:
                    raise ValueError('A task must link to its first required role')
            elif self.resources[source]['role']==self.resources[dest]['role']:
                raise ValueError('Link requires distinct roles')
            if e.get('accepted') and not e.get('once'):
                self.links.append(e)
        elif op=='files':
            paths=unique_names(e['paths'])
            gone=unique_names(e.get('deleted',[]))
            if set(paths)&set(gone):
                raise ValueError('An artifact cannot both change and disappear')
            if e.get('accepted'):
                self.file_events.append(e)
        elif op=='complete_visit':
            visit=identity(e['visit'])
            prior=self.by_id.get(visit)
            if (not prior or prior['kind']!='choice' or not prior.get('accepted')
                    or visit in self.acknowledgements):
                raise ValueError('Unknown or already acknowledged visit')
            self.acknowledgements[visit]=when
        else:
            task=self.task(identity(e['task']))
            if op in ('run','finish'):
                rid=identity(e['run_id'])
                if op=='run':
                    if task.phase=='running' or rid in self.run_ids:
                        raise ValueError('Pending run or repeated run ID')
                    self.run_ids.add(rid)
                elif task.phase!='running' or task.last['run_id']!=rid:
                    raise ValueError('Completion does not identify the pending run')
                status=e['status']
                if status not in ('running','failed','ok') or (status=='running' and op=='finish'):
                    raise ValueError('Invalid run state')
                if status=='failed':
                    identity(e['error'])
                if op=='finish':
                    # Inherit the start context. A one-off run remains a one-off across completion.
                    e={**task.last,**e,'once':bool(task.last.get('once') or e.get('once')),
                       'accepted':e.get('accepted',False)}
                if status!='ok' and e.get('accepted'):
                    raise ValueError('Only an accepted success can teach a habit')
                if status=='ok' and e.get('accepted') and not e.get('once'):
                    self.uses.append(e)
                if status=='failed':
                    task.failure=e
                task.last=e
                task.phase=status
            elif op=='choice':
                if e.get('accepted') and not e.get('once'):
                    self.uses.append(e)
            elif op=='pin_next':
                self.pin,self.pin_id=task.key,id_
            elif op=='cancel':
                self.retired.add(task.key)
                if self.pin==task.key:
                    self.pin=self.pin_id=None
            elif op in ('set_default','repair'):
                patch=mapping(e['patch'])
                if op=='repair':
                    if task.phase!='failed' or task.last['run_id']!=e['run_id']:
                        raise ValueError('Repair must identify the current failure')
                    task.phase='ready'
                if set(task.roles)&patch.keys():
                    raise ValueError('Use a new resource for a linked role')
                task.defaults.update(patch)
            if op in ('run','choice') and e.get('consumes_next') and self.pin==task.key:
                self.pin=self.pin_id=None
            if op!='choice':
                task.sources.append(id_)
        self.by_id[id_]=e


def project_prefix(events,project,at,offset):
    """Projection for already authorized events, e.g. a read-only in-memory replay."""
    state=Snapshot(identity(project),tick(at),offset)
    previous=-1
    for e in events:
        if e['project']!=project or e['time']>=at:
            continue
        if e['time']<previous:
            raise ValueError('Out-of-order events')
        previous=e['time']
        state.apply(e)
    return state


class Journal:
    """Use one handle per thread. Batch writes are atomic across projects for one owner."""
    def __init__(self,path,owner,offset):
        self.owner=identity(owner)
        if type(offset) is not int or not -840<=offset<=840:
            raise ValueError('Invalid UTC offset')
        self.offset=offset
        self.db=sqlite3.connect(path,timeout=20)
        try:
            with self.db:
                self.db.execute("""CREATE TABLE IF NOT EXISTS agent_v1_events (
                    seq INTEGER PRIMARY KEY,owner TEXT NOT NULL,project TEXT NOT NULL,
                    event TEXT NOT NULL,tick INTEGER NOT NULL,body TEXT NOT NULL,
                    UNIQUE(owner,project,event))""")
                self.db.execute("""CREATE INDEX IF NOT EXISTS agent_v1_prefix ON
                                    agent_v1_events(owner,project,tick,seq)""")
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def history(self,project,*,before=2**63-2):
        if self.db.in_transaction:
            raise ValueError('Use a committed snapshot')
        return self._history(project,before)

    def _history(self,project,before):
        return [json.loads(row[0]) for row in self.db.execute(
            'SELECT body FROM agent_v1_events WHERE owner=? AND project=? AND tick<? ORDER BY tick,seq',
            (self.owner,identity(project),tick(before)))]

    def snapshot(self,project,before):
        return project_prefix(self.history(project,before=before),project,before,self.offset)

    def record_batch(self,events:Iterable[dict]):
        if self.db.in_transaction:
            raise ValueError('Uncommitted transaction')
        state={}
        added=0
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            for event in events:
                try:
                    raw=canonical(mapping(event))
                    row=json.loads(raw)
                    p,event_id,when=identity(row['project']),identity(row['id']),tick(row['time'])
                    if when>=2**63-2:
                        raise ValueError('Timestamp too large')
                    exists=self.db.execute('SELECT body FROM agent_v1_events WHERE owner=? AND project=? AND event=?',
                                           (self.owner,p,event_id)).fetchone()
                    if exists:
                        if exists[0]!=raw:
                            raise ValueError('Conflicting immutable event')
                        continue
                    if p not in state:
                        prior=self._history(p,2**63-2)
                        state[p]=(project_prefix(prior,p,2**63-2,self.offset),prior[-1]['time'] if prior else -1)
                    snapshot,last=state[p]
                    if when<last:
                        raise ValueError('Stale event')
                    snapshot.apply(row)
                    state[p]=(snapshot,when)
                    self.db.execute('INSERT INTO agent_v1_events(owner,project,event,tick,body) VALUES (?,?,?,?,?)',
                                    (self.owner,p,event_id,when,raw))
                    added+=1
                except (KeyError,TypeError) as exc:
                    raise ValueError('Missing or malformed event field') from exc
        return added
