"""Common downstream task for raw and memory evidence; no model answers in prompt creation."""
from datetime import datetime
from itertools import product
from random import Random
from pathlib import Path
from functools import lru_cache
from .common import ROOT,RUN,read,sha,save,key,DAY
from .diary import record,query_text,date
from associative_memory.v1.evidence import score_events
from associative_memory.v1.request import Request
from associative_memory.v1.materials import retrieve
from associative_memory.v1.ranking import Settings

ARMS=('lightmem','lightmem_covered','v1_evidence','semantic_evidence','recent_evidence',
      'lightmem_60','covered_60','full_journal')
TOKENIZER=ROOT/'.local/tokenizer/tokenizer.json'
TOKENIZER_HASH='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
K=12
BUDGET=1536
SYSTEM="""你是一个双语项目接续助手。根据同一用户在本项目中过去的记录选择这次要接续的任务，或者找齐已指定任务联用的三项材料。只使用提供的证据，不执行任何操作。优先遵守仍然有效的页面约定，限期从发出当天算，过期后恢复此前有效约定。重复采纳比单次尝试可靠，近期持续的新习惯可能替代旧习惯，同一天的重复点击不能当成多天。遇到证据缺失、线索相互冲突或试用期结束且偏好不明，应追问。不要按候选顺序猜。
Select the best option from past records. A page and tag can be informative together. A temporary trial does not set a permanent preference. For linked materials follow script → source → preset. If ambiguous choose Q.
只输出严格 JSON 对象，唯一字段为 pick，值为一个候选字母或 Q。"""


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    assert sha(TOKENIZER)==TOKENIZER_HASH
    return Tokenizer.from_file(str(TOKENIZER))


def length(text):
    return len(tokenizer().encode(text,add_special_tokens=False).ids)


def options(case,q):
    reg=[e for e in case['events'] if e['kind']=='register']
    if q['task']:
        task=next(e for e in reg if e['task']==q['task'])
        roles=task['roles']
        groups=[[e['ref'] for e in case['events'] if e['kind']=='resource' and e['role']==role] for role in roles]
        choices=[dict(task=q['task'],materials=dict(zip(roles,values))) for values in product(*groups)]
    else:
        choices=[dict(task=e['task'],materials={}) for e in reg]
    # Pair-stable order; unrelated to latent preference or prior predictions.
    seed=key('options',q['project'],q['view'],q['context'],q['text'])
    Random(int(seed,16)).shuffle(choices)
    assert 1<=len(choices)<=16
    return {**dict(zip('ABCDEFGHIJKLMNOP',choices)), 'Q':dict(task=None,materials={})}


def display_options(case,opt):
    titles={e['task']:e['title'] for e in case['events'] if e['kind']=='register'}
    def label(o):
        if not o['task']:
            return '追问 / clarify'
        if not o['materials']:
            return o['task']+' '+titles[o['task']]
        return o['task']+' '+' '.join(f'{k}={v}' for k,v in o['materials'].items())
    return '\n'.join(k+'  '+label(v) for k,v in opt.items())


def pack(rows,*,bounded):
    """Stable top K, then chronological order. Use only complete records within budget."""
    selected=[]
    body=''
    subset=rows[:K if bounded else 60]
    if bounded:
        subset=sorted(subset,key=lambda x:x['text'][:10])
    for row in subset:
        updated=body+('\n' if body else '')+row['text']
        if not bounded or length(updated)<=BUDGET:
            selected.append(row)
            body=updated
    return dict(body=body or '(empty)',ids=[r['id'] for r in selected],n=len(selected),
                evidence_tokens=length(body or '(empty)'),skipped=min(len(rows),K if bounded else 60)-len(selected))


def event_cards(case):
    return {e['id']:dict(id=e['id'],text=date(e['time'])+' '+record(e,case['lang']=='zh'))
            for e in case['events']}


def scored_evidence(case,snapshot,q,encoder):
    request=Request.from_input({k:v for k,v in q.items() if k!='id'})
    candidates=[r for r in snapshot.by_id.values() if r['kind'] in ('choice','register','scope','resource','link')]
    scores=score_events(request,candidates,encoder)
    semantic=sorted(candidates,key=lambda r:(-scores[r['id']],-r['time'],r['id']))
    cards=event_cards(case)
    preferred=[]
    if q['task']:
        result=retrieve(snapshot,snapshot.task(q['task']),request,'v1',Settings(),encoder)
        for layer in result.details.get('support',[]):
            preferred.extend(layer[-3:])
    else:
        # Use only independently visible source rows. Never insert the planner's
        # prediction, confidence, interpreted effect, or any task from the key.
        local=[e for e in candidates if e.get('view')==q['view'] and e['kind']=='scope']
        confirmed=[e for e in candidates if e['kind']=='choice' and e.get('view')==q['view']
                   and e.get('context')==q['context'] and e.get('accepted') and not e.get('once')]
        page=[e for e in candidates if e['kind']=='choice' and e.get('view')==q['view']]
        preferred.extend(e['id'] for e in reversed(local))
        seen=set()
        for r in reversed(confirmed):
            marker=(r['task'],r['time']//DAY)
            if marker not in seen:
                preferred.append(r['id'])
                seen.add(marker)
        preferred.extend(e['id'] for e in reversed(page))
    ids=list(dict.fromkeys(preferred+[r['id'] for r in semantic]))[:K]
    # Dates are authoritative. Present the same chronology to all raw-event arms.
    order={e['id']:i for i,e in enumerate(case['events'])}
    return dict(v1_evidence=[cards[k] for k in sorted(ids,key=order.get)],
                semantic_evidence=[cards[k] for k in sorted([r['id'] for r in semantic[:K]],key=order.get)],
                recent_evidence=[cards[e['id']] for e in candidates[-K:]])


def light_rows(queries,q):
    found=queries[q['id']]
    result=[]
    for row in found:
        p=row['payload']
        text=p.get('memory') or p.get('original_memory') or p.get('compressed_memory') or ''
        result.append(dict(id=str(row['id']),text=str(p.get('time_stamp',''))[:10]+' '+text))
    return result


def question(case,q,evidence,opt):
    return ('历史记忆 / Records\n'+evidence['body']+'\n候选 / Options\n'+display_options(case,opt)+
            '\n当前请求 / Request\n'+query_text(case,q)+'\n只返回含 pick 字段的 JSON 对象。')
