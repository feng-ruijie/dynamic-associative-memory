"""Optional calendar-aware evidence reader. All annotations derive from dated source text."""
from datetime import datetime, timedelta
import re
from .budget import count_tokens
from .local_smoke import object_schema, text
from .reader import SHORT_READER
import json

_RELATIVE = re.compile(
    r'\b(?:(last|next|this) (year|month)|'
    r'(\d+|one|two|three|four) (days?|weeks?) (ago|earlier))\b'
    r'|去年|明年|上个月|下个月|本月|今年', re.I)
_ASK_TIME = re.compile(r'\b(when|what (?:day|month|year|date)|which (?:day|month|year)|how long|how many years|since when)\b'
                       r'|何时|什么时候|哪一天|哪年|哪月|哪天|多久|几年|日期',re.I)
_STAMP = re.compile(r'^\[([^\]]+)\] (.+?) \| [^:]+: (.*)$')
_CN = {'去年':('last','year'),'明年':('next','year'),'上个月':('last','month'),
       '下个月':('next','month'),'本月':('this','month'),'今年':('this','year')}
_NUMBERS = {'one':1,'two':2,'three':3,'four':4}
DATE_PROMPT = (" For a time question, convert relative expressions using the speaking turn's date. "
               "Return the event date in its supported precision: year only, month and year, or day month year. "
               "When only a week is known, name the week relative to the dated conversation. "
               "Do not infer an exact day from a month, or treat a future plan as completed.")


def resolve_dates(line):
    match=_STAMP.match(line)
    if not match:return []
    _,stamp,utterance=match.groups()
    for fmt in ('%I:%M %p on %d %B, %Y','%Y-%m-%d','%Y-%m-%dT%H:%M:%S%z'):
        try:
            date=datetime.strptime(stamp,fmt).date()
            break
        except ValueError:
            continue
    else:return []
    hints=[]
    for part in _RELATIVE.finditer(utterance.split(' (calendar: ')[0]):
        phrase=part.group().lower()
        rel,unit=(_CN[phrase] if phrase in _CN else (part[1],part[2]))
        if rel is not None:
            shift={'last':-1,'this':0,'next':1}[rel.lower()]
            if unit.lower()=='year':
                value=str(date.year+shift)
            else:
                year,month=divmod(date.year*12+date.month-1+shift,12)
                value=datetime(year,month+1,1).strftime('%B %Y')
        else:
            n=_NUMBERS.get(part[3].lower()) if not part[3].isdigit() else int(part[3])
            if n>1000:continue
            days=n*(7 if part[4].lower().startswith('week') else 1)
            event=date-timedelta(days=days)
            value=f'{event.day} {event:%B %Y}'
        hint=f'{phrase} = {value}'
        if hint not in hints:hints.append(hint)
    return hints


def annotate(context, budget, tokenizer):
    if count_tokens(context,tokenizer)>budget:raise ValueError('Input context exceeds declared budget')
    lines=context.split('\n')
    for i,line in enumerate(lines):
        hints=resolve_dates(line)
        if hints:
            expanded=line+' (calendar: '+', '.join(hints)+')'
            old=lines[i];lines[i]=expanded
            if count_tokens('\n'.join(lines),tokenizer)>budget:lines[i]=old
    return '\n'.join(lines)


def calendar_answer(cache, result, question, budget, tokenizer, *, temperature=0, max_output=384):
    enabled=bool(_ASK_TIME.search(question))
    context=annotate(result['context'],budget,tokenizer) if enabled else result['context']
    ids=result['source_ids']
    schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
    messages=[dict(role='system',content=SHORT_READER+(DATE_PROMPT if enabled else '')),
              dict(role='user',content=context+'\nQuestion: '+question)]
    response=cache.chat(messages,schema,'calendar_reader',max_output,temperature=temperature)
    value=json.loads(response['message']['content'])
    if not isinstance(value['answer'],str) or not isinstance(value['source_ids'],list) or not set(value['source_ids'])<=set(ids):
        raise ValueError('Invalid calendar answer')
    return value,context,enabled
