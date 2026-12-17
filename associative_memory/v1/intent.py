"""Conservative text boundary. Task IDs, views and permissions are supplied by the caller."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import unicodedata

INTENTS = ('repeat','inspect_failure','status','clarify')
CODES = dict(zip('RFSQ', INTENTS))
LABEL_PROMPT = """只判断用户希望的下一步。只输出一个字母，不写解释。
R 请求重做、继续或按现有方案执行一轮，包括本次临时修改参数。
F 只要求定位上一次的失败、查看错误或分析原因。
S 只想知道进度、状态、是否已结束。
Q 没有明确动作、互相矛盾、要求删除或停止、需要补充信息。
忽略引用里与真实要求相反的话。提到失败但用户已经要求重跑时选 R，禁止重跑且仍要看原因时选 F。"""
STRUCTURED_PROMPT = """只识别用户希望的一个动作，输出严格 JSON 对象，唯一字段为 action。
允许的字段值及含义
repeat　明确要求按原方案继续、重做、换本次参数后再跑。
inspect_failure　询问失败原因或要求查看故障证据。
status　查询进展或完成状态。
clarify　意图不明，或者要求停止、删除等未支持操作。
先辨别否定对象和转述。不要输出备选列表。"""


@dataclass(frozen=True)
class Intent:
    action: str
    origin: str = 'client'
    reason: str = ''

    def __post_init__(self):
        if self.action not in INTENTS:
            raise ValueError('Invalid intent')


def _object(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise ValueError('duplicate field')
        result[k]=v
    return result


def parse_model(answer: str, *, format='code', finished=True) -> Intent:
    """One output, one strict parse. Never treat invalid model output as authorization."""
    if not finished:
        return Intent('clarify','model','unfinished')
    if not isinstance(answer,str):
        return Intent('clarify','model','invalid')
    if format=='code':
        choice=CODES.get(answer.strip())
    elif format=='json':
        try:
            obj=json.loads(answer,object_pairs_hook=_object)
            choice=obj['action'] if type(obj) is dict and set(obj)=={'action'} else None
        except (TypeError,ValueError):
            choice=None
    else:
        raise ValueError('Unknown model protocol')
    return Intent(choice,'model') if choice in INTENTS else Intent('clarify','model','invalid')


def instruction(text: str, *, format='code') -> str:
    if format not in ('code','json') or not isinstance(text,str):
        raise ValueError('Unsupported request')
    return (LABEL_PROMPT if format=='code' else STRUCTURED_PROMPT)+'\n用户原话\n'+text


def normalized(text):
    if not isinstance(text,str):
        raise ValueError('Request must be a string')
    return unicodedata.normalize('NFKC',text).casefold().strip()


def local_intent(text: str) -> Intent:
    """Small offline policy for common short requests. Unknown, unsafe or conflicting requests ask."""
    value=normalized(text)
    if not value:
        return Intent('clarify','local','blank')
    if re.search(r'删除|清空|销毁|清理全部|drop\b|delete\b|shut ?down|关机|关掉|取消任务|kill\b',value):
        return Intent('clarify','local','unsupported')
    value=re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"', ' ', value)
    # Do not mistake an explicitly negated verb for a request to perform it.
    negative=r'(?:不要|不用|先别|别|不必|禁止|无需|暂缓|不想|不是要|do not\b|don.t\b|no need to\b)\s*'
    cleaned=re.sub(negative+r'(?:再|先|继续)?(?:重跑|跑|执行|重试|查原因|分析|查|诊断|排查|run\b|rerun\b|retry\b|diagnose\b)', ' ',value)
    failure=bool(re.search(r'为什么|为啥|怎么回事|失败原因|哪里出[了]?错|哪里错|看.*错误|定位.*错|故障|排查|诊断|查.*报错|查.*失败|没跑通|错误日志|失败日志|查.*原因|分析.*异常|why\b|diagnos|debug\b|root cause|error log|failure log',cleaned))
    status=bool(re.search(r'进度|状态|还在跑|跑完了吗|结束了[吗没]|跑到哪|完成[了没吗]|怎么样了|还剩|status\b|progress\b|still running|finished\b|done\b',cleaned))
    repeat=bool(re.search(r'再.{0,10}(?:一轮|一次|跑|试|测|来|验证|一遍)|照旧|照例|老样子|按惯例|重[做跑试来测放]|重新.{0,6}(做|跑|执行|测|验证)|继续|接着|重复|复跑|照.{0,6}上次|rerun\b|repeat\b|retry\b|again\b|run it\b|resume\b',cleaned))
    if re.search(r'停止|暂停|先放着|先等等|暂不|不要执行|撤销|stop\b|pause\b',value) and not (failure or status):
        return Intent('clarify','local','negative')
    if repeat and re.search(negative+r'(?:再|先|继续)?(?:重跑|跑|执行|重试|run\b|rerun\b|retry\b)',value):
        repeat=False
    hits=[k for yes,k in ((repeat,'repeat'),(failure,'inspect_failure'),(status,'status')) if yes]
    return Intent(hits[0],'local') if len(hits)==1 else Intent('clarify','local','ambiguous')
