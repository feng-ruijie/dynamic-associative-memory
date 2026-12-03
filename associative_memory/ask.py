"""Ask a question against an automatically constructed local demo run."""
import argparse
import json
import re
from pathlib import Path
from .cli import retriever_for
from .full_demo import answer
from .reader import read_evidence
from .model_cache import ModelCache
from .store import Store


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',required=True)
    p.add_argument('--namespace',default='career')
    p.add_argument('--mode',choices=['raw','vector','static','dynamic'],default='static')
    p.add_argument('--text',required=True)
    args=p.parse_args()
    if not Path(args.db).is_file(): raise FileNotFoundError(args.db)
    cache=ModelCache();rid=args.namespace+'__'+args.mode
    with Store(args.db) as store:
        before=store.state_hash(args.namespace,rid)
        result=retriever_for(store,rid).retrieve(rid,args.text)
        reader = read_evidence if store.get_run(rid)['config'].get('evidence_layout')=='compact' else answer
        value,response=reader(cache,result,args.text)
        if before!=store.state_hash(args.namespace,rid):raise RuntimeError('Query changed frozen memory')
    display_text = value['answer']
    if re.search(r'[\u3400-\u9fff]', args.text) and display_text.strip().lower().rstrip('.。') in {'unknown','不知道','未知'}:
        display_text = '现有记录不足以回答这个问题。'
    print(json.dumps(dict(question=args.text,display_text=display_text,answer=value,source_ids=result['source_ids'],
                         context_tokens=result['context_tokens'],context=result['context'],ranked=result['ranked']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
