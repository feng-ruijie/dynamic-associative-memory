"""A local, typed integration boundary. All results are inert JSON-serializable data."""
from __future__ import annotations
from dataclasses import replace
from copy import deepcopy

from .evidence import Lexical,score_events
from .journal import Journal
from .ranking import POLICIES,Selection, Settings, select
from .request import Intent,Request,Proposal,overrides,recognize
from .materials import retrieve

QUESTIONS = {
    'no_tasks':'这个项目还没有任务记录。你要接续哪项任务？',
    'no_evidence':'现有线索还不够。你指的是哪项任务？',
    'sparse_history':'当前线索只出现过很少几次。你要继续哪一项？',
    'competing_evidence':'有几项任务都符合这条线索，能指定一下吗？',
    'tie':'候选任务的支持度相同，能指定一下吗？',
    'multiple_names':'这句话涉及多项任务，要先处理哪一项？',
    'confirm_after_trial':'试用期已经结束。恢复原来的选项，还是继续用试用项？',
    'no_failure':'没找到这项任务的失败回执。你指的是哪次运行？',
    'task_unavailable':'这项任务不存在或已取消，请确认要接续的任务。',
    'target_unavailable':'原来的约定指向已失效的任务。现在要用哪一项？',
    'invalid':'最近一条偏好无法可靠识别，请确认当前约定。',
    'unclear':'最近一条偏好的适用范围或期限不明确，请确认。',
    'persistent_change':'这是只改本次参数，还是要改长期设置？',
    'invalid_parameter':'请确认本次要用的参数值。',
    'conflicting_parameters':'同一个参数出现了相互矛盾的值，请确认。',
    'unknown_parameter':'这项任务没有登记该参数，请确认任务和参数名。',
    'unresolved_role':'配置所需的材料缺失或存在冲突，请核对证据。',
    'missing_view':'需要确认当前工作页面。',
    'blank':'请说明你希望我做什么。',
    'unsupported':'这项操作超出了接续建议的范围，请明确处理方式。',
    'negative_repeat':'不会重跑。你要查看进度还是检查上次失败？',
    'clarify':'要再执行一轮、查看进度，还是检查之前的失败？'
}


def normalized_plan(plan):
    """Drop display-only annotations, never task, action, receipt or any argument."""
    return {k:v for k,v in plan.items() if k not in ('options','output','error')}


def clarify(snapshot,action,reason,*,chosen=None,diagnostics=None):
    selection=chosen or Selection(None,reason)
    metadata={**selection.details,**(diagnostics or {})}
    options=sorted(snapshot.visible)
    prompt=QUESTIONS.get(reason,QUESTIONS['clarify'])
    if reason=='unresolved_role' and metadata.get('missing') not in (None,'path_confidence'):
        prompt=f"请确认 {metadata['missing']} 对应的材料。"
    return Proposal(dict(action='clarify',options=options),reason,action,
                    selection.order,selection.evidence,(),{},metadata,prompt)


def finalize(snapshot,query,action,selection,*,policy,settings,similarity,provided=None):
    """Shared state resolver for concrete selections. No action can be executed here."""
    if action.action=='clarify':
        return clarify(snapshot,action,action.reason or 'clarify')
    if selection.task is None:
        return clarify(snapshot,action,selection.reason,chosen=selection)
    if selection.task not in snapshot.visible:
        return clarify(snapshot,action,'task_unavailable')
    task=snapshot.tasks[selection.task]
    details=dict(selection.details)
    material_ids={}
    support=list(selection.evidence)
    reason=selection.reason
    if action.action=='status':
        plan=dict(action='status',task=task.key,status=task.phase,
                  run_id=task.last['run_id'] if task.last else None)
    elif action.action=='inspect_failure':
        if not task.failure:
            return clarify(snapshot,action,'no_failure',chosen=selection)
        plan=dict(action='inspect',task=task.key,run_id=task.failure['run_id'],error=task.failure['error'])
    elif task.phase=='failed':
        reason='unrepaired_failure'
        plan=dict(action='inspect',task=task.key,run_id=task.last['run_id'],error=task.last['error'])
    elif task.phase=='running':
        reason='in_progress'
        plan=dict(action='check',task=task.key,run_id=task.last['run_id'])
    else:
        params,issue=overrides(query.text,query.override)
        if issue:
            return clarify(snapshot,action,issue,chosen=selection)
        if params.keys()-task.defaults.keys():
            return clarify(snapshot,action,'unknown_parameter',chosen=selection)
        args={**task.defaults,**params}
        if task.roles:
            if provided is None:
                retrieved=retrieve(snapshot,task,query,policy,settings,similarity)
                details['path']=retrieved.details
                support.extend(retrieved.evidence)
                if retrieved.missing:
                    selected=replace(selection,evidence=tuple(dict.fromkeys(support)))
                    return clarify(snapshot,action,'unresolved_role',chosen=selected,diagnostics={
                            **details,'missing':retrieved.missing,'task_candidate':task.key})
                material_ids=retrieved.ids
            else:
                material_ids=dict(provided)
                if set(material_ids)!=set(task.roles) or any(
                        ref not in snapshot.resources or snapshot.resources[ref]['role']!=role
                        for role,ref in material_ids.items()):
                    return clarify(snapshot,action,'unresolved_role',chosen=selection)
                support.extend(snapshot.resources[ref]['id'] for ref in material_ids.values())
            args.update({role:snapshot.resources[ref]['value'] for role,ref in material_ids.items()})
        plan=dict(action='propose',task=task.key,tool=task.tool,arguments=args,output='fresh')
    return Proposal(plan,reason,action,selection.order,tuple(dict.fromkeys(support)),
                    tuple(task.sources),material_ids,details)


class AgentMemory:
    """Use one handle per owner and thread. Reading never records a choice.

    owner, project, time, view, context, explicit task IDs, settings and accepted
    outcomes are trusted client inputs. Only pass sanitized application data.
    """
    def __init__(self, path, owner, *, offset_minutes=0, classifier=None, similarity=None, settings=None,
                 completion_feed=None):
        if completion_feed is not None and type(completion_feed) is not bool:
            raise ValueError('completion_feed must be True, False or None')
        self.completion_feed=completion_feed
        self._router=None
        self.journal=Journal(path,owner,offset_minutes)
        self.classifier=classifier
        self.similarity=similarity if similarity is not None else Lexical()
        self.settings=settings or Settings()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        self.journal.close()

    def record(self,event):
        return bool(self.record_batch([event]))

    def remember(self,project,*,id,time,kind,**fields):
        return self.record(dict(project=project,id=id,time=time,kind=kind,**fields))

    def record_batch(self,events):
        return self.journal.record_batch(events)

    def history(self,project,*,before=2**63-2):
        return self.journal.history(project,before=before)

    def snapshot(self,project,*,before):
        return self.journal.snapshot(project,before)

    def suggest(self,request,*,policy='v1'):
        return self.compare(request,policies=(policy,))[policy]

    def compare(self,request,*,policies=('semantic','binary','frequency','count','decay','reinforced','adaptive','v1')):
        q=Request.from_input(request)
        if not policies or set(policies)-set(POLICIES):
            raise ValueError('Unknown or empty policy list')
        snap=self.journal.snapshot(q.project,q.time)
        action=recognize(q,self.classifier)
        results={}
        for policy in policies:
            if action.action=='clarify':
                output=clarify(snap,action,action.reason or 'clarify')
            else:
                selection=select(snap,q,policy,self.settings,self.similarity)
                output=finalize(snap,q,action,selection,policy=policy,settings=self.settings,similarity=self.similarity)
            # No returned mutable field may change another policy's result.
            results[policy]=deepcopy(output)
        return results

    def forecast_activity(self,request):
        """Optional channel-level ranking for clients with explicit session metadata.

        Enable via completion_feed=True for reliable end events, False for no
        end events. Missing data must not be interpreted as a failed task.
        """
        if self.completion_feed is None:
            raise ValueError('Specify completion_feed when creating AgentMemory')
        from ..activity_router import ActivityRouter
        from ..session_recall import Visit
        from ..session_router import tokenize
        q=Request.from_input(request)
        if not q.channel:
            raise ValueError('Need an observed session channel')
        if self._router is None:
            self._router=ActivityRouter(completion_feed=self.completion_feed)
        snap=self.journal.snapshot(q.project,q.time)
        visits=[(Visit(e['time'],e['task'],e['channel'],tuple(tokenize(e.get('note','')))),
                 snap.acknowledgements.get(e['id'])) for e in snap.uses
                if e['kind']=='choice' and e.get('channel') and e['task'] in snap.visible]
        return self._router.forecast(visits,q.time,q.channel,tuple(tokenize(q.text)))

    def resolve_choice(self,request,*,task,materials=None):
        """Resolve a client or external retriever's untrusted choice against the same journal.

        An absent task always asks. A reader must supply every linked role itself.
        This method does not borrow the internal ranker to complete its answer.
        """
        q=Request.from_input(request)
        snap=self.journal.snapshot(q.project,q.time)
        result=recognize(q,self.classifier)
        if q.task is not None and task!=q.task:
            return clarify(snap,result,'task_unavailable')
        return finalize(snap,q,result,Selection(task,'external' if task else 'clarify'),
                        policy='v1',settings=self.settings,similarity=self.similarity,provided=materials or {})

    def recall(self,project,*,before,text,limit=5):
        """Find the most recent active value of each matching fact. Forget is logical revocation."""
        if type(limit) is not int or limit<1:
            raise ValueError('Invalid result limit')
        q=Request(project,before,text)
        snapshot=self.journal.snapshot(project,before)
        items=list(snapshot.facts.values())
        scores=score_events(q,items,self.similarity)
        ranked=sorted(items,key=lambda e:(-scores[e['id']],-e['time'],e['id']))
        return [dict(ref=e['ref'],text=e['text'],score=scores[e['id']],event=e['id'],time=e['time'])
                for e in ranked[:limit] if scores[e['id']]>0.]

    def companions(self,project,*,before,seed,limit=3,minimum_score=0.):
        """Return file suggestions, never open or change suggested paths."""
        from ..companion_memory import CompanionMemory
        snap=self.journal.snapshot(project,before)
        memory=CompanionMemory()
        for e in snap.file_events:
            memory.observe(e['id'],day=snap.day(e['time']),paths=e['paths'],deleted=e.get('deleted',()))
        return memory.suggest(seed,limit=limit,minimum_score=minimum_score)
