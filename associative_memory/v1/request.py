"""Public request/response objects and explicit one-off parameter extraction."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import re
from typing import Mapping
from .intent import Intent,INTENTS,local_intent,normalized
from .journal import identity,tick,canonical,mapping

_NUM = r'(?:-?\d+(?:\.\d+)?|[一二两三四五六七八九十]+)'
_PREFIX=r'\s*(?:改为|调到|换成|改成|设为|设成|设置为|设置成|定在|只开|为|用|取|到|改到|设置|改|=|:|is|to|of)?\s*'
_PARAM_PATTERNS = (
    ('workers', re.compile(r'(?:\bworkers?\b|并发(?:数|量|度)?|线程数)'+_PREFIX+'('+_NUM+r')',re.I)),
    ('workers', re.compile('('+_NUM+r')\s*(?:个)?\s*(?:并发|线程|\bworkers?\b)',re.I)),
    ('batch', re.compile(r'(?:\bbatch(?:[_ ]size)?\b|批量(?:大小)?)'+_PREFIX+'('+_NUM+r')',re.I)),
    ('model',re.compile(r'(?:模型|换成|改用|用|model|switch to)'+_PREFIX+r'(\d+(?:\.\d+)?\s*b)(?![a-z])',re.I))
)
_CHAR_NUM={'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}


@dataclass(frozen=True)
class Request:
    project: str
    time: int
    text: str = ''
    view: str | None = None
    context: str | None = None
    channel: str | None = None
    task: str | None = None
    intent: str | Intent | None = None
    override: dict = field(default_factory=dict)

    def __post_init__(self):
        identity(self.project)
        tick(self.time)
        if not isinstance(self.text,str):
            raise ValueError('Use a text request')
        for key in (self.view,self.context,self.channel,self.task):
            if key is not None:
                identity(key)
        if self.intent is not None and not isinstance(self.intent,Intent) and self.intent not in INTENTS:
            raise ValueError('Unknown intent')
        canonical(mapping(self.override))

    @classmethod
    def from_input(cls,value: Request | Mapping):
        if isinstance(value,cls):
            return value
        if not isinstance(value,Mapping):
            raise ValueError('Expected a Request or mapping')
        values=dict(value)
        if 'active_view' in values:
            other=values.pop('active_view')
            if 'view' in values and values['view']!=other:
                raise ValueError('Conflicting page identifiers')
            values['view']=other
        return cls(**values)


@dataclass(frozen=True)
class Proposal:
    """The API has no execution callback. A proposal contains data, not authority."""
    plan: dict
    reason: str
    intent: Intent
    ranking: tuple[tuple[str,float],...] = ()
    evidence: tuple[str,...] = ()
    state: tuple[str,...] = ()
    materials: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    question: str = ''

    @property
    def action(self):
        return self.plan['action']

    @property
    def task(self):
        return self.plan.get('task')

    def to_dict(self):
        return asdict(self)


def number(token):
    if token.isdecimal():
        return int(token)
    if len(token)==1 and token in _CHAR_NUM:
        return _CHAR_NUM[token]
    if token.count('十')==1:
        a,b=token.split('十')
        if (not a or a in _CHAR_NUM) and (not b or b in _CHAR_NUM):
            return _CHAR_NUM.get(a,1)*10+_CHAR_NUM.get(b,0)
    return -1


def overrides(text, declared=None):
    """Return only explicitly scoped values. Refuse ambiguous or invalid numbers."""
    out={}
    text=normalized(text)
    if re.search(r'默认|以后|长期|从今|今后|永久|always\b|permanent|default\b',text):
        if re.search(r'改|换|设|保存|写入|记住|set\b|change\b|switch\b',text):
            return {},'persistent_change'
    for param,pattern in _PARAM_PATTERNS:
        for match in pattern.finditer(text):
            if re.search(r'(?:上次|原来|之前|不要|别用|不是|禁止|previous|old|not)\s*$',text[:match.start()]):
                continue
            token=match[1]
            value=token.replace(' ','').upper() if param=='model' else number(token)
            if param!='model' and value<=0:
                return {},'invalid_parameter'
            if param in out and out[param]!=value:
                return {},'conflicting_parameters'
            out[param]=value
    for param,value in (declared or {}).items():
        if param in ('workers','batch') and (type(value) is not int or value<1):
            return {},'invalid_parameter'
        if param=='model' and (not isinstance(value,str) or not value.strip()):
            return {},'invalid_parameter'
        if param in out and out[param]!=value:
            return {},'conflicting_parameters'
        out[param]=value
    return out,''


def recognize(q, reader=None):
    """An explicit client intent takes precedence. Unsupported actions never become repeats."""
    if q.intent is not None:
        return q.intent if isinstance(q.intent,Intent) else Intent(q.intent)
    text=normalized(q.text)
    if not text:
        return Intent('clarify','guard','blank')
    if re.search(r'删除|销毁|清空|关机|取消任务|\b(?:delete|wipe|terminate|shutdown|cancel)\b',text):
        return Intent('clarify','guard','unsupported')
    if re.search(r'还没决定|拿不准|二选一|到底是|还是.*(?:没想好|不确定)|'
                 r'(?:重跑|再跑).{0,6}还是.{0,8}(?:失败|查)|not sure whether',text):
        return Intent('clarify','guard','ambiguous')
    if reader is not None:
        result=reader(q.text)
        if not isinstance(result,Intent):
            raise ValueError('The classifier must return an Intent')
    else:
        result=local_intent(text)
        if result.action=='clarify':
            # Support failure questions with an explicit negation of the other operation.
            if re.search(r'先别重新跑|不要(?:重跑|重试|执行)',text) and re.search(r'排查|原因|日志|为什么',text):
                result=Intent('inspect_failure','local')
            elif re.search(r'上回那套执行|重做上回|再处理|再按惯例|重做一次|重做一轮|'
                           r'\b(?:carry on|continue|run .{0,36}(?:more|again)|another (?:pass|go|run)|do the usual run)\b',text):
                result=Intent('repeat','local')
            elif re.search(r'之前.*报错|那次.*错误|调查.*失败|找.*失败|调出.*日志|失败.*日志|'
                           r'went wrong|caused.*fail|reason for.*fail|(?:last|recent|previous) failure|failure.*logs',text):
                result=Intent('inspect_failure','local')
            elif re.search(r'进行到|还有多久|是否.*结束|是否.*完成|有没有完成|how far along',text):
                result=Intent('status','local')
    if result.action=='repeat' and re.search(
            r'(?:别|不要|不必|不用|无需|禁止|暂停|暂不|请勿|不想)\s*(?:再|继续)?(?:重跑|重新|跑|执行|重试|重做|复跑)|'
            r'\b(?:do not|don.t|never)\s+(?:retry|run|rerun|repeat)|先别动|先别做',text):
        return Intent('clarify','guard','negative_repeat')
    return result
