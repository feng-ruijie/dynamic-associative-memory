"""Opt-in preference parsing. The host reviews the result before appending a scope event."""
from dataclasses import asdict
from ._core import edit_code

SYSTEM_PROMPT = """你为项目维护记忆。候选编号和界面由系统提供，日序从1开始。只按要求输出严格JSON，不输出推理过程。"""
WRITE_PROMPT = """判断用户希望怎样更新默认偏好。只输出一个大写代码，如 L 或 L3，不输出解释、括号或日期。
G：全项目长期固定。L：只在当前页面长期固定。
G后紧接连续天数：全项目临时设置。L后紧接连续天数：只对当前页面限期设置。比如本页从今天起七天写 L7。一周算 7 天。
C：撤销当前页面单独约定。R：撤销项目默认。
N：仅本次、不同意、引用或不改设置，不写入未来习惯。
U：想换，但范围或期限未说明。
Classify only the actual request. A one-off test is N. If duration or scope remains undecided, answer U. Return one code only.
用户原话
"""


def preference_fields(text, generate):
    """Return only op, scope and days. Never derive a trusted page, time or target from model output."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Preference text required")
    result, finished = generate(WRITE_PROMPT + text)
    code = result.strip() if finished is True and isinstance(result, str) else None
    return asdict(edit_code(code))
