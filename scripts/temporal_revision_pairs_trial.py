"""Isolate historical/current routing on real, already-confirmed revision pairs."""
import argparse
import re
from pathlib import Path

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, requested_view
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.natural_update_trial import TOKENIZER_SHA, context
from scripts.temporal_routing_trial import PROMPT


FIELDS = (
    ('c7dc5443','my win-loss record in the recreational volleyball league','3-2','5-2'),
    ('603deb26','the number of times I made a Negroni at home','5','10'),
    ('4b24c848','the number of tops I bought from H&M','3','5'),
    ('71315a70','the hours I spent on my abstract ocean sculpture','5-6','10-12'),
    ('50635ada','my frequent flyer status on United Airlines','Premier Silver','Premier Gold'),
    ('7a87bd0c','the number of weeks I stuck to my daily tidying routine','3','4'),
    ('9bbe84a2','my Apex Legends level goal','100','150'),
    ('6a27ffc2',"the number of videos of Corey Schafer's Python series I completed",'20','30'),
    ('18bc8abd','the brand of barbecue sauce I was obsessed with',"Sweet Baby Ray's",'Kansas City Masterpiece'),
    ('1cea1afa','the number of followers on my Instagram account','500','600'),
    ('184da446',"the number of pages I read in A Short History of Nearly Everything",'200','220'),
    ('ce6d2d27','the weekday of my cocktail-making class','Thursday','Friday'),
)
ARMS = ('recency', 'current_only', 'scope_aware', 'paired_timeline', 'before_update_snapshot')
LIVE_ARMS = ('current_only', 'scope_aware', 'before_update_snapshot')
NUMBERS = {word:str(i) for i,word in enumerate('zero one two three four five six seven eight nine ten'.split())}


def tokens(text):
    return [NUMBERS.get(w, w) for w in re.findall(r'[a-z0-9]+', text.casefold())]


def knows_value(answer, value):
    expected = tokens(value)
    actual = tokens(answer)
    if all(w.isdecimal() for w in expected):
        return [w for w in actual if w.isdecimal()]==expected
    return any(actual[i:i+len(expected)]==expected for i in range(len(actual)))


def register(runs, out, live=False):
    lookup={}
    sources=[]
    for folder in runs:
        f=folder/'contexts.json'
        sources.append(file_hash(f))
        candidates={r['id']:r for r in read_json(folder/'candidates.json')['cases']}
        for row in read_json(f)['cases']:
            lookup[row['id']] = row,candidates[row['id']]
    tasks=[]
    for identifier, field, old, new in FIELDS:
        verified, candidate=lookup[identifier]
        matching=[d for d in verified['decisions'] if d['accepted'] is not None
                  and set(tokens(old))<=set(tokens(d['accepted']['old']))
                  and set(tokens(new))<=set(tokens(d['accepted']['new']))]
        if not matching:
            raise ValueError('The frozen verified history does not contain the comparison pair: '+identifier)
        link=max(matching,key=lambda d:(candidate['notes'][str(d['new'])]['date'],d['similarity']))
        tasks.append(dict(id=identifier,field=field,old=old,new=new,pair=link))
    plan=dict(cases=tasks, source_context_sha256=sources,code_sha256=file_hash(Path(__file__)),
              model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),tokenizer_sha256=TOKENIZER_SHA,
              evidence_tokens=2000,max_notes=10,batch_size=8,arms=list(LIVE_ARMS if live else ARMS),
              scope='Conditional challenge on previously verified changes with real values from conversations. '
              'The earlier/current question doublets are constructed to isolate the requested time, '
              'not a held-out LongMemEval score. Every arm reuses the same candidate pool for a case.')
    if live:
        plan['live_memory_sha256'] = file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py')
        plan['live_budget_bytes'] = 6500
    out.mkdir(parents=True,exist_ok=True)
    path=out/'protocol.json'
    if path.exists() and read_json(path)!=plan:
        raise ValueError('The registered temporal contrast changed')
    if not path.exists():
        write_json(path,plan)
    return plan,lookup


def questions(plan, lookup):
    fingerprint=tokenizer_fingerprint()
    if fingerprint!=plan['tokenizer_sha256']:
        raise ValueError('Evidence tokenizer changed')
    rows=[]
    for task in plan['cases']:
        row,candidate=lookup[task['id']]
        notes=candidate['notes']
        previous,later=task['pair']['old'],task['pair']['new']
        ranks={int(i):v for i,v in candidate['recent'].items()}
        order=sorted(ranks,key=lambda i:(-ranks[i],-i))
        plain=context(order,notes,plan,fingerprint)
        current=context(order,notes,plan,fingerprint,{previous:[task['pair']['accepted']['old']]},{previous:later})
        paired=context(order,notes,plan,fingerprint,links={previous:later,later:previous})
        cutoff=notes[str(later)]['date']
        snapshot=context([i for i in order if notes[str(i)]['date']<cutoff],notes,plan,fingerprint)
        texts={'history':f"Before I updated this information, what was {task['field']}?",
               'current':f"What is the current value for {task['field']}?"}
        for intent,text in texts.items():
            historical=requested_view(text)=='history'
            if historical!=(intent=='history'):
                raise ValueError('The controlled question does not express its registered time scope')
            context_arms=dict(recency=plain,current_only=current,scope_aware=plain if historical else current,
                              paired_timeline=paired if historical else current,
                              before_update_snapshot=snapshot if historical else current)
            rows.append(dict(id=task['id'],intent=intent,question=text,expected=task['old'] if historical else task['new'],
                             competing=task['new'] if historical else task['old'],contexts=context_arms,
                             earlier_id=notes[str(previous)]['id'],later_id=notes[str(later)]['id']))
    return rows


def live_questions(plan, lookup):
    rows = []
    for task in plan['cases']:
        _, candidate = lookup[task['id']]
        notes = candidate['notes']
        older = notes[str(task['pair']['old'])]['id']
        later = notes[str(task['pair']['new'])]['id']
        namespace = task['id']
        with LiveMemory(':memory:') as memory:
            for _, record in sorted(notes.items(), key=lambda x: (x[1]['date'], int(x[0]))):
                memory.append(namespace, record['id'], record['text'], replaces=older if record['id']==later else None)
            for intent,q in (('history',f"Before I updated this information, what was {task['field']}?"),
                             ('current',f"What is the current value for {task['field']}?")):
                options = dict(limit=plan['max_notes'], budget_bytes=plan['live_budget_bytes'])
                current = memory.recall(namespace, q, **options)
                automatic = memory.recall(namespace, q, view='auto', **options)
                prefix = memory.recall(namespace, q, before_update=later, **options) if intent=='history' else current
                if intent=='history' and later in prefix['source_ids']:
                    raise ValueError('The historical query saw the later correction')
                views = {arm:dict(text=r['context'],ids=r['source_ids']) for arm,r in
                         [('current_only',current),('scope_aware',automatic),('before_update_snapshot',prefix)]}
                rows.append(dict(id=task['id'],intent=intent,question=q,expected=task['old'] if intent=='history' else task['new'],
                                 competing=task['new'] if intent=='history' else task['old'],contexts=views,
                                 earlier_id=older,later_id=later))
    return rows


def evaluate(plan, lookup, out, model):
    rows=live_questions(plan,lookup) if 'live_memory_sha256' in plan else questions(plan,lookup)
    prompts=[item['text']+'\nQuestion: '+r['question'] for r in rows for item in r['contexts'].values()]
    generated=iter(model.generate_many(PROMPT,prompts,60,plan['batch_size']))
    cases=[]
    for row in rows:
        arms={}
        for arm,record in row['contexts'].items():
            answer=next(generated)
            expected=knows_value(answer,row['expected'])
            competing=knows_value(answer,row['competing'])
            slot=row['earlier_id'] if row['intent']=='history' else row['later_id']
            arms[arm]=dict(answer=answer,right_state=expected and not competing,wrong_state=competing and not expected,
                           target_visible=slot in record['ids'],sources=record['ids'])
        cases.append(dict(id=row['id'],intent=row['intent'],question=row['question'],expected=row['expected'],arms=arms))
    summary={intent:{arm:{metric:sum(r['arms'][arm][metric] for r in cases if r['intent']==intent)
                          for metric in ('right_state','wrong_state','target_visible')} for arm in plan['arms']}
             for intent in ('history','current')}
    write_json(out/'answers.json',dict(protocol=plan,cases=cases,summary=summary,
                                      requests=model.fresh,batches=model.fresh_batches))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('register','answer'))
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--live',action='store_true',help='Use the application retrieval and revision boundary')
    args=p.parse_args()
    plan,lookup=register(args.runs,args.output,args.live)
    if args.action=='answer':
        evaluate(plan,lookup,args.output,DcuModel(args.model_dir,args.output/'receipts'))
    else:
        rows=live_questions(plan,lookup) if args.live else questions(plan,lookup)
        print(len(rows),'time-scope questions from',len(plan['cases']),'confirmed updates',flush=True)
