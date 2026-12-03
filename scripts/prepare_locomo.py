"""Fixed full-conversation LoCoMo subset, selected before evaluating methods."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--sample',default='conv-30')
parser.add_argument('--questions',type=int,default=30)
parser.add_argument('--seed',type=int,default=42)
args=parser.parse_args()
source=ROOT/'data/locomo/locomo10.json'
dataset=json.loads(source.read_text(encoding='utf-8'))
sample=next(s for s in dataset if s['sample_id']==args.sample)
conv=sample['conversation']; raw=[]
for session in sorted([k for k,v in conv.items() if k.startswith('session_') and isinstance(v,list)],key=lambda k:int(k.split('_')[1])):
    for turn in conv[session]:
        content='Speaker '+turn['speaker']+'says : '+turn['text']
        if turn.get('blip_caption'):content+=' [Image description: '+turn['blip_caption']+']'
        raw.append(dict(namespace_id=args.sample,interaction_id=turn['dia_id'],session_id=session,turn_id=turn['dia_id'],
                        speaker_id=turn['speaker'],speaker_role='person',content=content,recorded_at=conv.get(session+'_date_time'),source_order=len(raw),metadata={'original_text':turn['text']}))
known={r['interaction_id'] for r in raw}
eligible=[(i,q) for i,q in enumerate(sample['qa']) if q.get('category') in [1,2,4] and q.get('answer') is not None]
rng=random.Random(args.seed); selected=[]
for category in [1,2,4]:
    group=[row for row in eligible if row[1]['category']==category];rng.shuffle(group)
    selected.extend(group[:args.questions//3])
remaining=[row for row in eligible if row not in selected];rng.shuffle(remaining)
selected+=remaining[:max(0,args.questions-len(selected))]
labels=[]
for i,q in sorted(selected):
    evidence=q.get('evidence',[])
    # Missing or invalid annotations remain N/A, never selectively drop QA.
    sets=[evidence] if evidence and set(evidence)<=known else []
    labels.append(dict(query_id=f'q{i:04}',query=q['question'],category=q['category'],
                       evidence_sets=sets,answers=[str(q['answer'])]))
out=ROOT/'data/locomo'/args.sample;out.mkdir(exist_ok=True)
system=dict(schema_version=1,description='LoCoMo full conversation, no QA labels in builder input',
            namespaces=[dict(namespace_id=args.sample,raw_interactions=raw,memories=[],semantic_edges=[],support_queries=[])])
for name,payload in [('system.json',system),('evaluation.json',dict(schema_version=1,namespaces={args.sample:labels})),
    ('manifest.json',dict(sample=args.sample,source_sha256=sha256(source.read_bytes()).hexdigest(),raw_records=len(raw),
                          question_ids=[q['query_id'] for q in labels],question_count=len(labels),seed=args.seed,
                          selection='balanced categories 1/2/4 seeded sampling, fixed before results',full_history=True,
                          image_captions=True,speaker_prefix='same as upstream A-MEM evaluator',scope='单对话公开子集，不能代表完整LoCoMo或显著性'))]:
    (out/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(out,len(raw),len(labels))
