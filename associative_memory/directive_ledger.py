"""A compact, fail-closed scope protocol for durable, scheduled and transient choices."""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
from .scope_memory import Edit, Event, resolve

GRAMMAR = """你只提取用户对后续任务偏好的要求。每个编号只给一个代码，顺序不变。不要根据任务编号和记录日期猜期限。
G 项目各处长期默认。L 仅当前界面长期默认。G加连续天数或L加连续天数表示仅在该范围临时采用，如G3或L7，算上当天，按天计算，一周是7天。
R 删除项目级别偏好。C 清除当前界面的单独约定。N 只做这一回、不影响后续、仅转述、要求保持不变或否定变更。
U 想改变后续但作用域或持续多久不清楚。注意以用户最后的真实要求为准。请返回 {"codes":["代码",...]}，不得增加其他字段。"""
PLANNING = """处理任务接续。页面单独设置优先于项目默认。长期变更或清除会终止同范围之前的安排，清除页面后重新跟随项目。限期安排从当天算，到期恢复之前仍然有效的约定。忽略单次试验和引用的话。想改变偏好却未讲清范围或期限就追问，除非之后已明确解决。没有约定则参考同一页面反复采纳的选择，同日重复只算一次。请按要求输出任务编号，需追问填 null。"""


def parse_object(raw):
    def pairs(items):
        data = {}
        for key,value in items:
            if key in data:
                raise ValueError('duplicate fields')
            data[key]=value
        return data
    try:
        item = json.loads(raw,object_pairs_hook=pairs)
        return item if type(item) is dict else None
    except (ValueError,TypeError):
        return None


def edit_code(value):
    if not isinstance(value,str):
        return Edit('invalid')
    if value in ('N','U'):
        return Edit('ignore' if value=='N' else 'unclear')
    if value in ('C','R'):
        return Edit('clear','page' if value=='C' else 'project')
    if re.fullmatch('[GL]([1-9][0-9]{0,3})?',value):
        region = 'page' if value[0]=='L' else 'project'
        return Edit('window',region,int(value[1:])) if len(value)>1 else Edit('set',region)
    return Edit('invalid')


def parse_batch(raw,count):
    obj = parse_object(raw)
    if not obj or set(obj)!={'codes'} or not isinstance(obj['codes'],list) or len(obj['codes'])!=count:
        return [Edit('invalid') for _ in range(count)]
    return [edit_code(x) for x in obj['codes']]


def compile_history(history,edits):
    """Join immutable observed targets to model-derived lifetimes, never model-derived target IDs."""
    if sum(bool(e['text']) for e in history)!=len(edits):
        raise ValueError('Every directive needs exactly one assessment')
    results = []
    stream = iter(edits)
    for e in history:
        op = next(stream) if e['text'] else Edit('use')
        if not e['target'] and op.op in ('set','window'):
            op = Edit('invalid')
        results.append(Event(e['id'],e['day'],e['view'],e['target'],op))
    return results


@dataclass(frozen=True)
class Ledger:
    history: tuple[Event,...]

    @classmethod
    def from_batch(cls,history,raw):
        edits = parse_batch(raw,sum(bool(r['text']) for r in history))
        return cls(tuple(compile_history(history,edits)))

    def retrieve(self,roster,*,day,view,explicit=None):
        return resolve(self.history,roster,day=day,view=view,explicit=explicit)
