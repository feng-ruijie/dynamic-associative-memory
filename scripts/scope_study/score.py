"""Strict scope scoring. Do not use these labels to repair or replace model output."""
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import re,sys
from associative_memory import scope_memory as sm
from scripts.return_study.grade import parse,read_answers,compare
from .io import RUN,sha,read,save,now,receipt


def decoded_edit(raw):
    obj = parse(raw['output'])
    if raw['finish']!='eos' or not obj or set(obj)!={'op','scope','days'} or obj['op'] not in (
            'set','window','once','clear','ignore','unclear'):
        return sm.Edit('invalid')
    try:
        return sm.Edit(**obj)
    except (TypeError,ValueError):
        return sm.Edit('invalid')


def hand_rule(text):
    """Small lexical comparator with explicit lifetime parsing, frozen before development scores."""
    local = re.search('这页|当前页|本页|这张|这里|这个页|这一页|本视图',text)
    scope = 'page' if local else 'project'
    if re.search('不要撤|别撤|别动|不改变|只是提到|不要改|不必改',text):
        return sm.Edit('ignore')
    if re.search('取消|撤销|清除|清空|撤回|删掉|撤掉',text):
        return sm.Edit('clear',scope)
    duration = re.search(r'([一二两三四五六七八九十]|\d+)\s*天',text)
    if duration:
        v = duration[1]
        n = int(v) if v.isdigit() else '零一二三四五六七八九十'.index(v.replace('两','二'))
        if n:
            return sm.Edit('window',scope,n)
    if re.search('本次|单次|一次性|试一下|这一回|只.*轮|临时跑一遍|就这|不保留',text):
        return sm.Edit('once')
    if re.search('以[后往]|今后|默认|一直|固定|每次|往后|长期|都先选|后续',text):
        return sm.Edit('set',scope)
    return sm.Edit('unclear')


def case_inputs(row,decisions):
    events = []
    for e in row['history']:
        effect = decisions[e['id']] if e['text'] else sm.Edit('use')
        events.append(sm.Event(e['id'],e['day'],e['view'],e['target'],effect))
    return events


def evaluate(folder):
    start = perf_counter()
    answers,decode_time = read_answers(folder)
    cases = read(folder/'input.json')
    gold = read(folder/'labels.json')
    links = read(folder/'evidence.json')
    jobs = {(x['key'],x['method'],x['event']):x['job'] for x in links}
    assert len(jobs)==len(answers)==len(links)
    outputs,confusion,write_log = [],Counter(),[]
    accounting = defaultdict(Counter)
    for row,truth in zip(cases,gold,strict=True):
        key = row['id']
        assert key==truth['id']
        q = row['query']
        choices = {}
        def job(method,event=None):
            j = jobs[key,method,event]
            raw = answers[j]
            accounting[method].update(calls=1,input_tokens=raw['input_tokens'],output_tokens=raw['output_tokens'],
                                     caps=int(raw['finish']!='eos'))
            return raw
        for method in ('full','recent'):
            raw = job(method)
            obj = parse(raw['output'])
            valid = (raw['finish']=='eos' and obj and set(obj)=={'task'} and
                    (obj['task'] is None or type(obj['task'])==str and obj['task'] in row['cards']))
            choices[method] = dict(target=obj['task'] if valid else 'INVALID',reason='reader' if valid else 'invalid')
        writes,heuristic = {},{}
        for e in row['history']:
            if not e['text']:
                continue
            pred = decoded_edit(job('write',e['id']))
            if not e['target'] and pred.op in ('set','window'):
                pred = sm.Edit('invalid')
            writes[e['id']] = pred
            heuristic[e['id']] = hand_rule(e['text'])
            if not e['target'] and heuristic[e['id']].op in ('set','window'):
                heuristic[e['id']] = sm.Edit('invalid')
            ref = truth['edits'][e['id']]
            confusion[ref['op']+'/'+pred.op]+=1
            write_log.append(dict(key=key,event=e['id'],prediction=asdict(pred),rule=asdict(heuristic[e['id']]),
                                  expected=ref,correct=asdict(pred)==ref))
        oracle = {k:sm.Edit(**v) for k,v in truth['edits'].items()}
        for method,decisions,kw in [
          ('scope',writes,{}),('rule',heuristic,{}),('typed',oracle,{}),
          ('no_window',writes,dict(use_windows=False)),('no_page',writes,dict(separate_pages=False)),
          ('include_once',writes,dict(teach_exceptions=True))]:
            events = case_inputs(row,decisions)
            decision = sm.resolve(events,row['cards'],day=q['day'],view=q['view'],**kw)
            choices[method]=asdict(decision)
        inert = [sm.Event(e['id'],e['day'],e['view'],e['target'],sm.Edit('use'))
                 for e in row['history'] if e['target']]
        choices['decay'] = asdict(sm.vote(inert,q['view']))
        choices['latest'] = dict(target=next((e.target for e in reversed(inert) if e.view==q['view']),None))
        outputs.append(dict(id=key,domain=truth['project'],pair=truth['pair'],scenario=truth['scenario'],
                            truth=truth['target'],methods=choices))
    save(folder/'forecast.json',outputs)
    save(folder/'edits.json',write_log)
    panels = {}
    for k in ['all',*sorted({row['scenario'] for row in outputs})]:
        subset = [r for r in outputs if k=='all' or r['scenario']==k]
        summary,success = {},{}
        for m in outputs[0]['methods']:
            pairs = defaultdict(list)
            count = Counter()
            hits = []
            for r in subset:
                guess = r['methods'][m]['target']
                ok = guess==r['truth']
                pairs[r['pair']].append(ok)
                hits.append(ok)
                count['correct' if ok else 'excess_ask' if guess is None else 'wrong']+=1
                count['invalid']+=int(guess=='INVALID')
                count['needed_ask']+=int(r['truth'] is None)
            summary[m] = dict(n=len(subset),correct=count['correct'],wrong=count['wrong'],
                   extra_ask=count['excess_ask'],invalid=count['invalid'],needed_ask=count['needed_ask'],
                   both=sum(len(v)==2 and all(v) for v in pairs.values()),
                   loss=(5*count['wrong']+count['excess_ask'])/len(subset))
            success[m]=hits
        panels[k]=dict(stats=summary,n=len(subset))
        if k=='all':
            panels[k]['scope_gain']={m:compare(success['scope'],z,subset) for m,z in success.items() if m!='scope'}
        print(k,len(subset),*(summary[m]['correct'] for m in ('latest','decay','full','recent','rule','scope','typed')))
    info = dict(write_count=len(write_log),correct=sum(p['correct'] for p in write_log),
                    rule_correct=sum(p['rule']==p['expected'] for p in write_log),confusion=confusion)
    receipt(folder/'report.json',dict(done=now(),seconds=perf_counter()-start,summary=panels,writes=info,
            tokens=accounting,cost=read(folder/'finished.json'),decode_seconds=decode_time,model=read(folder/'environment-0.json'),
            script=sha(Path(__file__)),scorer=sha(Path(sm.__file__)),outputs=sha(folder/'forecast.json'),
            note='Automatic missing or malformed writes act as uncertainty barriers, never as accepted selections. '
                 'Typed uses annotated edits only as a diagnostic. No manual repair, retry or best-of selection.'))
    print(info)


if __name__=='__main__':
    assert __debug__
    evaluate(RUN/sys.argv[1])
