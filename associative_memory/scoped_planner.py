"""Non-executing plans combining confirmed directives with observed daily habits."""
from dataclasses import dataclass
from . import task_resume
from .directive_ledger import parse_object,edit_code
from .scope_memory import Edit,Event,resolve
from .session_recall import DAY

FORMAT = """你负责将已发生的用户偏好更改写成代码，候选编号和日期由客户端记录。每条独立阅读，输出恰好四个字段 {"a":"代码","b":"代码","c":"代码","d":"代码"}，字段值都要是字符串。不允许遗漏，不要重复题号。
G 整个项目以后都这么做。L 仅当前页面以后都这么做。明确连续多少天的安排，在字母后直接加天数，例 G5 全项目五天，L7 该页一周。R 取消项目级默认。C 撤销这张页面的专用偏好。N 仅做这回、已否定或只转述建议，均不改以后。U 确实想改后续，但范围或期限还没定。一次性操作不能推测为持续一天。以用户最后的意图为准。"""


def decode_fields(text):
    item = parse_object(text)
    if item is None or set(item)!=set('abcd'):
        return [Edit('invalid')]*4
    return [edit_code(item[k]) for k in 'abcd']


def active_decision(events,roster,now,view,*,offset_minutes=0,explicit=None,**options):
    """Accept prior events with millisecond ticks. Lifetimes count local calendar days."""
    if type(offset_minutes) is not int or abs(offset_minutes)>14*60 or type(now) is not int or now<0:
        raise ValueError('Invalid local clock')
    def date(tick):
        # Two phase points within a day: visible events, then query. The
        # original tick cutoff is applied first, even on the current day.
        return 2*(1+(tick+offset_minutes*60000)//DAY)
    items=[]
    for event_id,tick,page,task,edit in events:
        if tick>=now:
            continue
        stamp = date(tick)
        scaled = Edit('window',edit.scope,edit.days*2) if edit.op=='window' else edit
        items.append((tick,Event(event_id,stamp,page,task,scaled)))
    items.sort(key=lambda r:r[0])
    return resolve([e for _,e in items],roster,day=date(now)+1,view=view,explicit=explicit,**options)


@dataclass(frozen=True)
class ScopedPlan:
    plan: dict
    reason: str
    evidence: tuple
    state: tuple


def recommend(history,updates,request,*,offset_minutes=0,**options):
    """Use trusted client bindings. Unknown intent is outside this resolver."""
    project,tick = request['project'],request['time']
    visible = [row for row in history if row['project']==project and row['time']<tick]
    tasks,pin,accepted = task_resume._replay(visible,project)
    fallback,reason = task_resume.plan(visible,request,policy='ask')
    def sources(t):
        return tuple(e['id'] for e in visible if e['task']==t)
    if request.get('task') is not None or pin or len(tasks)<=1:
        return ScopedPlan(fallback,reason,(),sources(fallback.get('task')))
    view = request.get('active_view')
    if not view:
        return ScopedPlan(fallback,'missing_view',(),())
    uses = [('visit/'+e['id'],e['time'],e['view'],e['task'],Edit('use')) for e in accepted if e.get('view')]
    changes = [('edit/'+key,t,where,task,op) for key,t,where,task,op in updates]
    choice = active_decision(uses+changes,tasks,tick,view,offset_minutes=offset_minutes,**options)
    if choice.target is None:
        return ScopedPlan(fallback,choice.reason,choice.evidence,())
    picked,basis = task_resume.plan(visible,dict(request,task=choice.target),policy='ask')
    return ScopedPlan(picked,choice.reason if picked['action']!='clarify' else basis,
                      choice.evidence,sources(choice.target))


class ScopedPlanner:
    """Store only accepted structured updates, not user text, in an existing journal."""
    def __init__(self,journal,*,offset_minutes=0):
        self.journal = journal
        if type(offset_minutes) is not int or abs(offset_minutes)>14*60:
            raise ValueError('Invalid UTC offset')
        self.offset_minutes = offset_minutes
        with journal.db:
            journal.db.execute("""CREATE TABLE IF NOT EXISTS scope_changes(
               seq INTEGER PRIMARY KEY,owner TEXT NOT NULL,project TEXT NOT NULL,id TEXT NOT NULL,
               tick INTEGER NOT NULL,view TEXT NOT NULL,target TEXT,op TEXT NOT NULL,
               region TEXT NOT NULL,days INTEGER NOT NULL,UNIQUE(owner,project,id))""")
            journal.db.execute("""CREATE INDEX IF NOT EXISTS scope_time ON
                               scope_changes(owner,project,tick,seq)""")

    def record(self,project,*,source,when,view,target,effect):
        """Append one confirmed update. Automatic predictions are not feedback."""
        j=self.journal
        for name in (project,source,view):
            j._identity(name)
        j._tick(when)
        if target is not None:
            j._identity(target)
        if not isinstance(effect,Edit) or effect.op=='use':
            raise ValueError('Supply a typed directive. Daily habits come only from accepted runs.')
        if effect.op in ('set','window') and not target:
            raise ValueError('A preference needs a task')
        values = (when,view,target,effect.op,effect.scope,effect.days)
        scope = j.owner,project
        with j.db:
            j.db.execute('BEGIN IMMEDIATE')
            prior = j.db.execute('SELECT tick,view,target,op,region,days FROM scope_changes WHERE '
                          'owner=? AND project=? AND id=?',(*scope,source)).fetchone()
            if prior is not None:
                if tuple(prior)!=values:
                    raise ValueError('Conflicting change')
                return False
            if effect.op in ('set','window'):
                active,_,_=task_resume._replay(j.history(project,before=when+1),project)
                if target not in active:
                    raise ValueError('Task was not active')
            latest = j.db.execute('SELECT MAX(tick) FROM scope_changes WHERE owner=? AND project=?',scope).fetchone()[0]
            if latest is not None and latest>when:
                raise ValueError('Out of sequence')
            j.db.execute('INSERT INTO scope_changes(owner,project,id,tick,view,target,op,region,days) '
                         'VALUES (?,?,?,?,?,?,?,?,?)',(*scope,source,*values))
        return True

    def suggest(self,request):
        j=self.journal
        project=j._identity(request['project'])
        tick=j._tick(request['time'])
        if j.db.in_transaction:
            raise ValueError('Use a committed snapshot')
        with j.db:
            j.db.execute('BEGIN')
            history=j.history(project,before=tick)
            rows=j.db.execute('SELECT id,tick,view,target,op,region,days FROM scope_changes '
                         'WHERE owner=? AND project=? AND tick<? ORDER BY tick,seq',
                         (j.owner,project,tick)).fetchall()
        updates=[(i,t,v,k,Edit(op,scope,n)) for i,t,v,k,op,scope,n in rows]
        return recommend(history,updates,request,offset_minutes=self.offset_minutes)
