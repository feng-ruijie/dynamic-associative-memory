"""Compare restored automatic memory links on MemConflict's supplied questions."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CANDIDATES, CAPS, reader_message
from scripts.memconflict_pool_audit import user_notes
from scripts.memconflict_revision_trial import DATA_SHA, READER
from scripts.natural_update_trial import word_metrics


SEED = 2026121073
COUNTS = {'dynamic_conflict':4,'static_conflict':2,'conditional_conflict':2}
PROMPT = READER.replace('dated user statements','chronologically numbered user statements')


def register(args, timed):
    if file_hash(args.data)!=DATA_SHA or timed['data_sha256']!=DATA_SHA:
        raise ValueError('The native evaluation requires the registered MemConflict source')
    limits = {int(p):n for p,n in timed['limits'].items()}
    cases, streams = [], {}
    with args.data.open(encoding='utf-8') as source:
        for persona,line in enumerate(source):
            if persona not in limits:
                continue
            profile = json.loads(line)
            notes = list(user_notes(profile))
            counts = Counter(row['session'] for row in notes)
            streams[persona] = notes[:limits[persona]]
            pools = defaultdict(list)
            boundary, seen = 0, set()
            for session in sorted(profile['Full_Session_Chain'],key=lambda s:s['Session_ID']):
                sid = session['Session_ID']
                boundary += counts[sid]
                if boundary>limits[persona]:
                    break
                if not boundary:
                    continue
                for item in session.get('Session_Questions',[]):
                    kind = item.get('conflict_type')
                    question = item.get('question')
                    answer = item.get('answer')
                    if kind not in COUNTS or not isinstance(question,str) or not question.strip() or answer is None:
                        continue
                    if question.casefold() in seen:
                        continue
                    seen.add(question.casefold())
                    pools[kind].append(dict(persona=persona,session=sid,boundary=boundary,kind=kind,
                                            id=item['question_id'],question=question,reference=str(answer)))
            for kind,size in COUNTS.items():
                cases.extend(Random(f'{SEED}:{persona}:{kind}').sample(pools[kind],size))
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,
                timed_writer_protocol_sha256=file_hash(args.timed_protocol),seed=SEED,
                profile_counts=COUNTS,caps=list(CAPS),cases=cases,reader_prompt=PROMPT,
                encoder_sha256=EMBED_SHA,encoder_code_sha256=file_hash(args.encoder),
                model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),answer_tokens=ANSWER_TOKENS,batch_size=BATCH,
                scope='Supplied MemConflict questions in the same seven histories. Questions are frozen before '
                      'timed-reader scores. Both arms see only original user turns through the question session. '
                      'Report normalized word F1 and exact match, without the paper\'s model judge.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The native evaluation registration changed')
    write_json(path,plan)
    print('NATIVE_REGISTERED',len(cases),'questions across',len(streams),'histories',flush=True)
    return plan,streams


def replay(memory, notes, links):
    for sequence,note in enumerate(notes,1):
        key,text = note['id'],note['text']
        edge = links.get(key)
        if edge is None:
            memory.append('native',key,text)
            continue
        result = memory.receive('native',key,text,candidate_ids=[edge['target']],judge=lambda *_:json.dumps(edge))
        if result.get('possible_change')!=edge or result['sequence']!=sequence:
            raise ValueError('A persisted link cannot be restored at its original turn')


def prepare(memory, case, encoder, tokenizer, policies):
    question,boundary = case['question'],case['boundary']

    @lru_cache(maxsize=2048)
    def tokens(context):
        return writer_input_size(tokenizer,PROMPT,reader_message(context,boundary,question))

    rows = []
    for cap in CAPS:
        for policy in policies:
            with_links = policy=='timed_links'
            found = memory.recall('native',question,view='linked_history' if with_links else 'history',
                                 as_of=boundary,encoder=encoder,limit=CANDIDATES+2,candidate_limit=CANDIDATES,
                                 follow_possible=with_links,budget_bytes=50_000_000,
                                 context_fits=lambda text:tokens(text)<=cap)
            context = found['context']
            count = tokens(context)
            if count>cap or found['as_of']!=boundary or any(r['seq']>boundary for r in found['records']):
                raise ValueError('Native evaluation exceeded its token or time boundary')
            rows.append(dict(case,cap=cap,policy=policy,sources=found['source_ids'],
                             input_tokens=count,message=reader_message(context,boundary,question)))
    return rows


def score(args,timed,plan,streams):
    links = {}
    policies = ('history',)
    if args.links is not None:
        produced = read_json(args.links)
        if produced['protocol']!=timed:
            raise ValueError('The linked replay does not match the frozen writer run')
        links = produced['links']
        policies += ('timed_links',)
    encoder = get_encoder(args.encoder)
    reader = get_reader(args)
    rows = []
    for persona,notes in streams.items():
        encoder.encode_many(['\n'+n['text'] for n in notes])
        with LiveMemory(':memory:') as memory:
            replay(memory,notes,links.get(str(persona),{}))
            for case in plan['cases']:
                if case['persona']==persona:
                    rows.extend(prepare(memory,case,encoder,reader.tokenizer,policies))
        print('NATIVE_RETRIEVED',persona,len(rows),flush=True)
    cache = {}
    if args.plain_cache is not None:
        prior = read_json(args.plain_cache)
        if prior['protocol']!=plan or prior['links_sha256'] is not None:
            raise ValueError('The cached plain answers did not use this registered comparison')
        cache = {row['request_sha256']:row['answer'] for row in prior['rows']}
    messages = {sha256(row['message'].encode()).hexdigest():row['message'] for row in rows}
    fresh = [key for key in messages if key not in cache]
    cache.update(zip(fresh,reader.generate_many(PROMPT,[messages[key] for key in fresh],ANSWER_TOKENS,BATCH),
                     strict=True))
    for row in rows:
        key = sha256(row.pop('message').encode()).hexdigest()
        answer = cache[key]
        f1,exact = word_metrics(answer,row['reference'])
        row.update(answer=answer,request_sha256=key,f1=f1,exact=exact)
    summary = []
    for policy in policies:
        for cap in CAPS:
            for kind in ('all',*COUNTS):
                group = [r for r in rows if (r['policy'],r['cap'])==(policy,cap) and (kind=='all' or kind==r['kind'])]
                summary.append(dict(policy=policy,cap=cap,kind=kind,n=len(group),
                                    mean_f1=100*mean(r['f1'] for r in group),exact=sum(r['exact'] for r in group),
                                    unknown=sum(r['answer'].strip().strip('.').casefold()=='unknown' for r in group),
                                    mean_input=mean(r['input_tokens'] for r in group)))
    result = dict(protocol=plan,links_sha256=file_hash(args.links) if args.links else None,
                  generated=len(fresh),summary=summary,rows=rows)
    write_json(args.output/'results.json',result)
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timed-protocol',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--links',type=Path)
    parser.add_argument('--plain-cache',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    timed = read_json(args.timed_protocol)
    plan,streams = register(args,timed)
    score(args,timed,plan,streams)
