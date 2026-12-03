"""Apply the official LoCoMo F1 functions to saved answers, without BERTScore."""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import string
import numpy as np
import regex
from nltk.stem import PorterStemmer
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from associative_memory.run_validation import load_completed_run
parser=argparse.ArgumentParser()
parser.add_argument('--run',required=True)
parser.add_argument('--labels',default=str(ROOT/'data/locomo/conv-30/evaluation.json'))
args=parser.parse_args()
source=ROOT/'.local/baselines/locomo_evaluation.py'
tree=ast.parse(source.read_text(encoding='utf-8'))
names={'normalize_answer','f1_score','f1'}
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
if len(functions)!=3: raise ValueError('Official scorer shape changed')
scope=dict(regex=regex,string=string,Counter=Counter,np=np,ps=PorterStemmer())
exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),scope)
manifest, labels, rows=load_completed_run(args.run,args.labels)
lookup={(ns,q['query_id']):q for ns,qs in labels.items() for q in qs}
run=Path(args.run);groups=defaultdict(list);scored=[]
for row in rows:
    gold=lookup[(row['namespace_id'],row['query_id'])]
    category=gold['category'];pred=row['answer']['answer'];refs=gold['answers']
    if category not in (1,2,4):raise ValueError('This fixed scorer protocol accepts categories 1/2/4 only')
    score=max(float(scope['f1' if category==1 else 'f1_score'](pred,ref)) for ref in refs)
    mode=row.get('mode','amem_original_core');groups[mode].append(score)
    scored.append(dict(mode=mode,namespace_id=row['namespace_id'],query_id=row['query_id'],category=category,answer=pred,references=refs,official_f1=score))
report=dict(scoring='LoCoMo official category1=f1, categories2/4=f1_score',source_sha256=sha256(source.read_bytes()).hexdigest(),
            results_sha256=sha256((run/'results.jsonl').read_bytes()).hexdigest(),completion_checked=True,
            means={k:sum(v)/len(v) for k,v in groups.items()},counts={k:len(v) for k,v in groups.items()},cases=scored,
            scope='固定清单中的公开对话子集，分数采用 LoCoMo 的题型评分函数。')
(run/'official_scores.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'means':report['means'],'counts':report['counts']},ensure_ascii=False,indent=2))
