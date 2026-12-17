"""Audit where exact old/new value mentions drop out of the evidence pipeline."""
import argparse
import json
from pathlib import Path
import re
from unicodedata import normalize

from associative_memory.cli import read_json, write_json
from scripts.live_memory_trial import file_hash
from scripts.memconflict_revision_trial import choose_pool


def tokens(value):
    value = normalize('NFKC', str(value)).casefold()
    value = re.sub(r'(?<=\d),(?=\d{3}\b)', '', value)
    return ' '.join(re.findall(r'\w+', value))


def contains(text, value):
    return f' {value} ' in f' {text} '


def leaves(value, path=()):
    if isinstance(value, dict):
        return {key: item for name, inner in value.items() for key, item in leaves(inner, (*path, name)).items()}
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return {path: tokens(value)}
    return {}


def annotated_pairs(updates, reference):
    reference = tokens(reference)
    pairs = []
    for update in updates:
        before, after = leaves(update.get('Before')), leaves(update.get('After'))
        for key in sorted(before.keys() & after.keys()):
            old, new = before[key], after[key]
            if old != new and min(len(old), len(new)) >= 3 and all(contains(reference,v) for v in (old,new)):
                pairs.append(dict(attribute=update['Attribute'], field=list(key), prior=old, latest=new))
    return pairs


def user_notes(persona):
    for session in sorted(persona['Full_Session_Chain'], key=lambda row: row['Session_ID']):
        sid = session['Session_ID']
        dialogue = session.get('Session_Dialogue') or {}
        for key in sorted(dialogue, key=lambda name: int(name.rsplit('_',1)[1])):
            for index, message in enumerate(dialogue[key]):
                value = message.get('content')
                if message.get('role') == 'user' and isinstance(value,str) and value.strip():
                    yield dict(id=f'{sid}/{key}/{index}', session=sid, date=session['Date'], text=value)


def audit(data, protocol_path, result_path):
    protocol = read_json(protocol_path)
    sample = protocol['sample']
    if file_hash(data) != sample['source_sha256']:
        raise ValueError('The dataset differs from the experiment protocol')
    with data.open(encoding='utf-8') as source:
        personas = {i:json.loads(line) for i,line in enumerate(source) if i in sample['profiles']}
    notes = {pid:list(user_notes(persona)) for pid,persona in personas.items()}
    sessions = {pid:{s['Session_ID']:s for s in persona['Full_Session_Chain']} for pid,persona in personas.items()}
    scored = {}
    if result_path:
        results = read_json(result_path)
        if results['protocol'] != protocol:
            raise ValueError('The result differs from the registered protocol')
        scored = {(r['persona'],r['session'],r['qid']):r for r in results['cases']}
    rows = []
    for case in sample['cases']:
        if case['kind'] != 'dynamic_conflict':
            continue
        persona, sid, qid = (case[k] for k in ('persona','session','qid'))
        selected = notes[persona][:case['cutoff']]
        pool, _ = choose_pool(selected,case['question'],sid)
        pairs = annotated_pairs(sessions[persona][sid].get('Updated_Attributes',[]),case['reference'])
        indexed = {row['id']: row for row in selected}
        phrases = {row['id']:tokens(row['text']) for row in selected}
        for pair in pairs:
            old = {row['id'] for row in selected if row['session']<sid and contains(phrases[row['id']],pair['prior'])}
            new = {row['id'] for row in selected if row['session']==sid and contains(phrases[row['id']],pair['latest'])}
            shortlisted = {selected[i]['id'] for i in pool}
            arms = {}
            result = scored.get((persona,sid,qid))
            if result:
                for name, arm in result['arms'].items():
                    cited = set(arm['sources'])
                    ans = tokens(arm['answer'])
                    arms[name] = dict(prior=bool(cited&old),latest=bool(cited&new),
                                      answer_mentions_both=contains(ans,pair['prior']) and contains(ans,pair['latest']),
                                      newest_prior_session_used=max((indexed[k]['session'] for k in cited&old),default=None))
            rows.append(dict(persona=persona,session=sid,qid=qid,**pair,
                             prior_available=bool(old),prior_shortlisted=bool(old&shortlisted),
                             latest_available=bool(new),latest_shortlisted=bool(new&shortlisted), arms=arms))
    summary = dict(value_pairs=len(rows), questions=len({(r['persona'],r['session'],r['qid']) for r in rows}))
    for name in ('prior_available','prior_shortlisted','latest_available','latest_shortlisted'):
        summary[name] = sum(r[name] for r in rows)
    if scored and rows:
        summary['arms'] = {a:dict(prior=sum(r['arms'][a]['prior'] for r in rows),
                                  latest=sum(r['arms'][a]['latest'] for r in rows),
                                  both_values_mentioned=sum(r['arms'][a]['answer_mentions_both'] for r in rows))
                           for a in rows[0]['arms']}
    return dict(summary=summary, pairs=rows, source_sha256=sample['source_sha256'],
                scope='Exact normalized mentions of distinct before/after values that appear in the published '
                      'reference and in the same session update metadata. This audit measures textual coverage.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--results',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    result = audit(args.data,args.protocol,args.results)
    write_json(args.output,result)
    print(result['summary'])
