"""Additional checks for a live client. The frozen evaluation uses the underlying V1 directly."""
from __future__ import annotations

import re
from dataclasses import replace

from ._core import core, normalized, recognize, overrides

_QUOTE = re.compile(r"""[“”「」『』"‘’\x60]|(?:^|[\s:])'[^']+'""")
_STOP = re.compile(
    r"暂缓|停止|撤销|放着|暂停|休眠|先等等|取消|关闭|不用动|别动|算了|打住|清除|清空|"
    r"删除|关机|中断|作废|清理|"
    r"\b(?:shut ?down|stop|cancel|pause|abort|remove|erase|destroy|delete|wipe|"
    r"kill|terminate|hold off|stand by|do nothing|leave .{0,48}alone|never mind)\b"
)
_NO = re.compile(
    r"不要|不必|不想|不用|无需|不许|禁止|暂不|先别|(?<![分区特])别|请勿|别再|没让|没说|"
    r"不打算|不需要|不是要|不再|不能|不准|不希望|"
    r"\b(?:not|no|never|don['’]?t|won['’]?t|shouldn['’]?t|without|avoid|refrain)\b"
)
_AMBIGUOUS = re.compile(
    r"(?:重[跑做试]|再[跑做来]|查|看|执行|分析|诊断|继续|接着|检查|进度|要).{0,12}还是|二选一|要不要|是不是该|能不能先讨论|不知道|没想好|没决定|如果|假如|假设|比如|举例|"
    r"翻译|改写|转述|复述|引号|要是|"
    r"\b(?:either|or|if|whether|unsure|suppose|example|translate|rewrite|quote|imagine)\b"
)
_STATUS = re.compile(
    r"进度|状态|跑完|结束了|还有多久|还剩|跑到哪|到哪了|进行到|怎么样了|是否完成|还在跑|跑得怎样|"
    r"\b(?:status|progress|done|finished|still running|any updates?|how far along)\b"
)
_FAILURE = re.compile(
    r"(?:失败|报错|出错|异常|错误|故障|挂了).{0,12}(?:缘由|原因|根因)|排查|诊断|查错|哪里出错|怎么回事|异常日志|错误日志|失败日志|"
    r"(?:为什么|为啥|为何|怎么|查|看|分析|定位|原因).{0,24}(?:失败|错|没跑通|挂|崩|异常|原因)|"
    r"\b(?:why .{0,54}(?:fail\w*|break|crash\w*)|error|diagnos\w*|traceback|"
    r"debug|root cause|failure|went wrong|failed run)\b"
)
_REPEAT = re.compile(
    r"再.{0,8}(?:跑|做|测|来|试|验证|执行|一轮|一次|一遍)|"
    r"接着|继续|照旧|照例|按惯例|照常|老样子|重新|重来|复跑|复测|重[跑做试测]|"
    r"\b(?:repeat|redo|rerun|resume|retry|continue|try again|run it|one more (?:time|pass|round)|"
    r"another (?:pass|go|round|run)|run .{0,40}again|go again|carry on)\b"
)
_CONFIG = re.compile(
    r"换(?:个|一个)?模型|改.{0,6}(?:并发|参数|批量|线程|模型)|批量|并发|线程数|模型|"
    r"\b(?:workers?|batch|model|switch to)\b"
)


def _read_only(text):
    status = bool(_STATUS.search(text))
    failure = bool(_FAILURE.search(text))
    if status != failure:
        return core.Intent("status" if status else "inspect_failure", "local")
    return None


def guarded(q, reader):
    """The host can supply an explicit, trusted structured intent. Never elevate an untrusted string."""
    if q.intent is not None:
        return q
    s = normalized(q.text)
    # A curly apostrophe inside a Latin word is punctuation, not a quoted command.
    s = re.sub(r"(?<=[a-z])’(?=[a-z])", "'", s)

    def blocked(reason):
        return core.Intent("clarify", "guard", reason)
    if not s:
        decision = blocked("blank")
    elif _QUOTE.search(s) or _AMBIGUOUS.search(s):
        decision = blocked("clarify")
    elif _STOP.search(s):
        decision = blocked("unsupported")
    elif _NO.search(s):
        # For a negative request allow a clearly positive read-only clause,
        # e.g. “不要重跑，只查上次为什么失败”.
        clauses = re.split(r"[,。.!?！？;；\n]|但(?:是)?|只(?:想|要)?(?=查|看)|\b(?:but|just|only)\b", s)
        positive = " ".join(c for c in clauses if not _NO.search(c))
        decision = _read_only(positive) or blocked("negative_repeat")
    elif reader is not None:
        decision = recognize(q, reader)
    else:
        read = _read_only(s)
        repeat = bool(_REPEAT.search(s))
        # Several distinct requests in a single message need clarification.
        if (read and repeat) or (_FAILURE.search(s) and _STATUS.search(s)):
            decision = blocked("clarify")
        elif read:
            decision = read
        elif repeat:
            decision = core.Intent("repeat", "local")
        else:
            decision = blocked("clarify")
    if decision.action == "repeat":
        params, issue = overrides(s, q.override)
        if issue:
            decision = blocked(issue)
        elif _CONFIG.search(s) and not params:
            decision = blocked("invalid_parameter")
    return replace(q, intent=decision)


def model_classifier(generate):
    """Adapt generate(prompt) -> (text, ended_normally). No retry, guessing, or text extraction."""
    def classify(text):
        raw, finished = generate(core.instruction(text, format="json"))
        return core.parse_model(raw, format="json", finished=finished is True)
    return classify
