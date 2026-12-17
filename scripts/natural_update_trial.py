"""Compare semantic retrieval, recency, and verified revalidation on LongMemEval-S."""
import argparse
import json
import re
import textwrap
from datetime import datetime
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.budget import count_tokens, tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


SOURCE_SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
SOURCE_REV = '98d7416c24c778c2fee6e6f3006e7a073259d48f'
TOKENIZER_SHA = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
SAMPLE_SEED = 20261207290
ARMS = ('semantic', 'recency', 'verified_update')
ANSWER_PROMPT = ('Answer the user question from the dated conversation notes. Use the most recent verified '
                 'value for a fact that changed, and preserve independent facts. A [superseded] span is '
                 'an old value. Answer briefly in plain text; if the notes give no answer, say Unknown.')
VERIFY_PROMPT = ('Consider two statements made by the same user, in order. Mark a change only when the later '
                 'statement provides a different current value for the same entity and attribute. A separate '
                 'event, additional list item, suggestion, or unrelated fact is not a change. Return one JSON '
                 'object with keys old and new. For a change, old is the exact short outdated value copied '
                 'from the earlier statement; new is the exact replacement copied from the later statement. '
                 'If the two statements do not demonstrate a change, return {"old":"","new":""}. '
                 'Example: Earlier: My commute is 45 minutes. Later: Since moving, my commute is 20 minutes. '
                 'Output: {"old":"45 minutes","new":"20 minutes"}.')


def parse_date(value):
    return datetime.strptime(value, '%Y/%m/%d (%a) %H:%M')


def get_sessions(case):
    cutoff = parse_date(case['question_date'])
    visible = []
    for sid, stamp, session in zip(case['haystack_session_ids'], case['haystack_dates'],
                                   case['haystack_sessions'], strict=True):
        day = parse_date(stamp)
        if day <= cutoff:
            visible.append((day, sid, session))
    return sorted(visible, key=lambda item: item[0])


def register(data, out, holdout_of=None):
    if file_hash(data) != SOURCE_SHA:
        raise ValueError('The public LongMemEval-S file differs from its pinned release')
    source = {r['question_id']:r for r in read_json(data)}
    eligible = {'knowledge-update': [], 'single-session-user': []}
    future_evidence = []
    for key, row in source.items():
        category = row['question_type']
        if category not in eligible or key.endswith('_abs') or row['answer'] is None:
            continue
        visible = {s for _,s,_ in get_sessions(row)}
        if not set(row['answer_session_ids']) <= visible:
            future_evidence.append(key)
            continue
        eligible[category].append(key)
    rng = Random(SAMPLE_SEED)
    previous = None
    if holdout_of is not None:
        previous = read_json(holdout_of)
        if previous['source_sha256'] != SOURCE_SHA or previous['model_revision'] != MODEL_REVISION:
            raise ValueError('The earlier cohort used different data or weights')
        used = {key for members in previous['selected'].values() for key in members}
        eligible = {kind:[key for key in members if key not in used] for kind,members in eligible.items()}
    sizes = [('knowledge-update',len(eligible['knowledge-update']) if previous else 20),
             ('single-session-user',12 if previous else 10)]
    selected = {kind:rng.sample(sorted(eligible[kind]), n) for kind,n in sizes}
    plan = dict(dataset='LongMemEval-S cleaned', source_sha256=SOURCE_SHA, source_revision=SOURCE_REV,
                sample_seed=SAMPLE_SEED, selected=selected, excluded_future_evidence=sorted(future_evidence),
                code_sha256=file_hash(Path(__file__)), model_revision=MODEL_REVISION, weights=list(SHARD_HASHES),
                dtype='BF16', arms=list(ARMS), evidence_tokens=2000, tokenizer_sha256=TOKENIZER_SHA,
                max_notes=10, batch_size=8,
                scope='Use all user turns up to the official question timestamp. Candidate updates are proposed '
                'from earlier and later user turns; the verifier receives neither the evaluation question nor '
                'its reference answer or marked sessions. This is a query-time revalidation diagnostic. '
                'Report local word F1 and exact match, not the official LLM-judge score.')
    if holdout_of is not None:
        plan['excluded_cohort_protocol_sha256'] = file_hash(holdout_of)
    out.mkdir(parents=True, exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed) != plan:
        raise ValueError('The registered public evaluation differs')
    if not fixed.exists():
        write_json(fixed, plan)
    print({k:len(v) for k,v in selected.items()}, 'future-label exclusions', len(future_evidence), flush=True)
    return plan, source


def notes_for(case):
    result = []
    for day, sid, session in get_sessions(case):
        for index, turn in enumerate(session):
            if turn.get('role') != 'user':
                continue
            for part, text in enumerate(textwrap.wrap(turn['content'], width=1800, replace_whitespace=False)):
                result.append(dict(id=f'{sid}/{index}/{part}', date=day.isoformat(timespec='minutes'),
                                   session=sid, text=text))
    return result


def candidate_pairs(notes, vectors, scores, semantic_order):
    pairs = []
    for earlier in semantic_order[:6]:
        similarity = vectors @ vectors[earlier]
        later = [j for j in semantic_order[:36] if notes[j]['date'] > notes[earlier]['date']
                 and notes[j]['session'] != notes[earlier]['session']
                 and similarity[j] >= .64 and scores[j] >= scores[earlier] - .17]
        if later:
            j = max(later, key=lambda i: (.55*similarity[i]+.45*scores[i], notes[i]['date']))
            pairs.append(dict(old=earlier, new=j, similarity=float(similarity[j])))
    return pairs


def retrieve(plan, source, out, encoder):
    results = []
    for category, cases in plan['selected'].items():
        for key in cases:
            case = source[key]
            notes = notes_for(case)
            if not notes:
                raise ValueError('No user history in the selected case')
            vectors = encoder.encode_many([r['text'] for r in notes])
            scores = vectors @ encoder.encode(case['question'])
            order = sorted(range(len(notes)), key=lambda i: (-scores[i], -i))
            recent = {i:.85*float(scores[i])+.15*i/max(1,len(notes)-1) for i in order[:48]}
            pairs = candidate_pairs(notes, vectors, scores, order)
            selected_notes = set(order[:48]) | {p['new'] for p in pairs}
            results.append(dict(id=key, category=category, visible_user_notes=len(notes), semantic=order[:48],
                recent=recent, notes={str(i):notes[i] for i in sorted(selected_notes)}, pairs=pairs))
            print(key, category, len(notes), 'visible notes,', len(pairs), 'update candidates', flush=True)
    write_json(out/'candidates.json', dict(protocol=plan, cases=results))


def pair_prompt(old, new):
    return f"Earlier ({old['date']}): {old['text']}\nLater ({new['date']}): {new['text']}"


def checked_revision(text, old, new, *, allow_single_digit=False):
    try:
        found = json.loads(text[text.index('{'):text.rindex('}')+1])
        before, after = found['old'], found['new']
        if not isinstance(before,str) or not isinstance(after,str):
            return None
        before, after = before.strip(), after.strip()
        if (not before or not after or len(before)>100 or len(after)>100 or before.casefold()==after.casefold()
                or old['text'].count(before)!=1 or after not in new['text']):
            return None
        for value, note in ((before,old),(after,new)):
            if len(value)==1 and (not allow_single_digit or not re.fullmatch(r'[0-9]', value)
                    or len(re.findall(r'(?<![\w.,])'+re.escape(value)+r'(?!\w|[.,]\d)', note['text']))!=1):
                return None
        return dict(old=before,new=after)
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def context(order, notes, plan, fingerprint, masks=None, links=None):
    masks, links = masks or {}, links or {}
    rendered = []
    chosen = set()
    for i in order:
        members = [links.get(i, i), i] if i in links else [i]
        for k in members:
            if k in chosen or len(chosen) == plan['max_notes']:
                continue
            n = notes[str(k)]
            text = n['text']
            for value in masks.get(k, ()):
                text = text.replace(value, '[superseded]', 1)
            item = f"[{n['id']}] {n['date']} | {text}"
            proposal = sorted([*rendered, (n['date'], k, item)])
            text = '\n'.join(item for _,_,item in proposal)
            if count_tokens(text,fingerprint) <= plan['evidence_tokens']:
                chosen.add(k)
                rendered = proposal
    return dict(text='\n'.join(x[2] for x in rendered), ids=[notes[str(k)]['id'] for _,k,_ in rendered],
                sessions=sorted({notes[str(k)]['session'] for _,k,_ in rendered}))


def evaluate(plan, source, out, model):
    prepared = read_json(out/'candidates.json')
    if prepared['protocol'] != plan:
        raise ValueError('Prepared candidates have a different registration')
    checks = [(row, pair) for row in prepared['cases'] for pair in row['pairs']]
    prompts = [pair_prompt(row['notes'][str(pair['old'])],row['notes'][str(pair['new'])]) for row,pair in checks]
    votes = iter(model.generate_many(VERIFY_PROMPT,prompts,112,plan['batch_size']))
    fingerprint=tokenizer_fingerprint()
    if fingerprint != plan['tokenizer_sha256']:
        raise ValueError('The budget tokenizer differs from the fixed comparison')
    ready = []
    for row in prepared['cases']:
        notes = row['notes']
        masks, links = {}, {}
        decisions = []
        recent = {int(k):v for k,v in row['recent'].items()}
        for pair in row['pairs']:
            earlier,later = pair['old'],pair['new']
            response = next(votes)
            accepted = checked_revision(response, notes[str(earlier)], notes[str(later)])
            if accepted:
                masks[earlier] = [accepted['old']]
                links[earlier] = later
            decisions.append(dict(**pair, accepted=accepted, response=response))
        base_order = sorted(recent,key=lambda i:(-recent[i],-i))
        contexts = {'semantic':context(row['semantic'],notes,plan,fingerprint),
                    'recency':context(base_order,notes,plan,fingerprint),
                    'verified_update':context(base_order,notes,plan,fingerprint,masks,links)}
        ready.append(dict(id=row['id'], category=row['category'], decisions=decisions, contexts=contexts))
    write_json(out/'contexts.json',dict(protocol=plan,cases=ready))
    messages = []
    for r in ready:
        q = source[r['id']]
        messages.extend(c['text']+f"\nQuestion as of {q['question_date']}: {q['question']}" for c in r['contexts'].values())
    answers = iter(model.generate_many(ANSWER_PROMPT,messages,72,plan['batch_size']))
    scored = []
    for r in ready:
        q = source[r['id']]
        gold = set(q['answer_session_ids'])
        evidence = [s for s in get_sessions(q) if s[1] in gold]
        latest = evidence[-1][1] if evidence else None
        rows = {}
        for arm, memory in r['contexts'].items():
            answer = next(answers)
            f1, exact = word_metrics(answer,str(q['answer']))
            rows[arm] = dict(answer=answer,f1=f1,exact=exact,latest_visible=latest in memory['sessions'],
                             marked_session_recall=len(gold & set(memory['sessions']))/len(gold) if gold else None)
        scored.append(dict(id=r['id'],category=r['category'],accepted=sum(bool(k['accepted']) for k in r['decisions']),arms=rows))
    summary={g:{a:dict(n=len(subset),f1=100*mean(x['arms'][a]['f1'] for x in subset),
               exact=sum(x['arms'][a]['exact'] for x in subset),latest_visible=sum(x['arms'][a]['latest_visible'] for x in subset))
               for a in ARMS} for g in plan['selected'] for subset in ([x for x in scored if x['category']==g],)}
    write_json(out/'answers.json',dict(protocol=plan,cases=scored,summary=summary,
                                      requests=model.fresh,batches=model.fresh_batches))
    print('LONGMEMEVAL',summary,flush=True)


def word_metrics(prediction, reference):
    words = lambda text: set(re.findall(r'[a-z0-9]+', text.casefold()))-{'a','an','the'}
    actual = words(prediction)
    options = [reference]
    alias = re.search(r'\s*\(or ([^)]+)\)\s*$',reference,re.I)
    if alias:
        options = [reference[:alias.start()],alias[1]]
    expected = [words(value) for value in options]
    return max(2*len(actual&value)/max(1,len(actual)+len(value)) for value in expected), any(actual==value for value in expected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('register','retrieve','answer'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--holdout-of',type=Path)
    args=p.parse_args()
    plan,source=register(args.data,args.output,args.holdout_of)
    if args.action=='retrieve':
        retrieve(plan,source,args.output,get_encoder(args.encoder))
    elif args.action=='answer':
        evaluate(plan,source,args.output,DcuModel(args.model_dir,args.output/'model_receipts'))
