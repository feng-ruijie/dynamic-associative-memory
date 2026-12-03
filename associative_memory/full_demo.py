"""End-to-end local LLM demo with automatic formation, retrieval and answers."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
from collections import Counter

from .budget import count_tokens, tokenizer_fingerprint
from .cli import write_json
from .config import Config
from .evaluation import evidence_metrics, mean
from .formation import form_memories, form_retained_notes, link_memories
from .local_smoke import object_schema, text
from .model_cache import ModelCache, SemanticEncoder, ROOT
from .retrieval import Retriever
from .reader import read_evidence
from .evidence import compact_config
from .store import Store
from .run_validation import verify_unused_build

ANSWER_PROMPT=('只根据提供的历史记忆回答问题。缺少证据时回答“不知道”，不要用常识猜测。'
               '答案简短，只输出所问的实体、日期或结论。source_ids列出真正支持答案的原始source编号；拒答可为空。输出指定JSON。')


def answer(cache, result, question):
    ids=result['source_ids']
    schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
    response=cache.chat([dict(role='system',content=ANSWER_PROMPT),dict(role='user',content=result['context']+'\n问题：'+question)],schema,'answering',384)
    value=json.loads(response['message']['content'])
    if not isinstance(value.get('answer'),str) or not isinstance(value.get('source_ids'),list) or not set(value['source_ids'])<=set(ids):
        raise ValueError('Invalid answer or citation')
    return value,response


def normalized(value):
    return ''.join(re.findall(r'[a-z0-9\u3400-\u9fff]',value.casefold()))


def answer_metrics(prediction, references):
    if not references: return dict(exact_match=None,char_f1=None)
    pred=normalized(prediction); p=Counter(pred)
    def f1(reference):
        g=Counter(normalized(reference)); overlap=sum((p&g).values())
        if not p and not g: return 1.0
        return 2*overlap/(sum(p.values())+sum(g.values())) if overlap else 0.0
    return dict(exact_match=int(any(pred==normalized(ref) for ref in references)),char_f1=max(map(f1,references)))


def main(argv=None):
    parser=argparse.ArgumentParser(description='本机完整记忆系统 demo')
    parser.add_argument('--output')
    parser.add_argument('--data',default=str(ROOT/'data/demo/system.json'))
    parser.add_argument('--labels',default=str(ROOT/'data/demo/evaluation.json'))
    parser.add_argument('--budget',type=int,default=512)
    parser.add_argument('--profile',choices=['legacy','compact'],default='legacy')
    parser.add_argument('--formation',choices=['extract','retain'],default='retain')
    parser.add_argument('--reuse-built',help='复用自动提取/建边快照，仅用于开发诊断，不能覆盖原输出')
    args=parser.parse_args(argv)
    out=Path(args.output).resolve() if args.output else ROOT/'runs'/datetime.now(timezone(timedelta(hours=8))).strftime('full-%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    cache=ModelCache(); encoder=SemanticEncoder(cache)
    cfg=Config(direct_k=10,seed_k=3,semantic_degree_cap=5,usage_degree_cap=5,max_selected_nodes=12,
               budget_bytes=16000,budget_tokens=args.budget,tokenizer_sha256=tokenizer_fingerprint(),
               encoder_id=encoder.model_id,embedding_digest=cache.digests[encoder.model_id])
    if args.profile=='compact':
        cfg=compact_config(cfg)
    # Gold and user-created memory/edge annotations are never sent to builders.
    system=json.loads(Path(args.data).read_text(encoding='utf-8'))
    namespaces=[s['namespace_id'] for s in system['namespaces']]
    if args.reuse_built:
        import shutil
        build_manifest_path=Path(args.reuse_built).parent/'build_manifest.json'
        if not build_manifest_path.is_file():raise ValueError('Reuse requires build_manifest.json provenance')
        provenance=json.loads(build_manifest_path.read_text(encoding='utf-8'))
        if provenance.get('built_sha256')!=sha256(Path(args.reuse_built).read_bytes()).hexdigest():
            raise ValueError('Reused construction snapshot checksum differs from provenance')
        if provenance.get('data_sha256')!=sha256(Path(args.data).read_bytes()).hexdigest():
            raise ValueError('Reused construction input differs from current input')
        if provenance.get('formation')!=args.formation or provenance.get('models')!=cache.digests:
            raise ValueError('Reused formation method or model digests differ from requested run')
        shutil.copy2(args.reuse_built,out/'memory.sqlite')
    with Store(out/'memory.sqlite') as store:
        if args.reuse_built: verify_unused_build(store,system)
        if not args.reuse_built:
            formation=(form_memories if args.formation=='extract' else form_retained_notes)(store,cache,system)
            links=link_memories(store,cache,encoder,namespaces)
            write_json(out/'formation_audit.json',formation)
            write_json(out/'link_counts.json',links)
        store.backup(out/'built.sqlite')
        write_json(out/'build_manifest.json',dict(formation=args.formation,models=cache.digests,
            data_sha256=sha256(Path(args.data).read_bytes()).hexdigest(),
            built_sha256=sha256((out/'built.sqlite').read_bytes()).hexdigest()))
        modes=['raw','vector','static','dynamic']; checks=[]; results=[]
        for scenario in system['namespaces']:
            ns=scenario['namespace_id']
            for mode in modes: store.create_run(ns+'__'+mode,ns,mode,cfg.to_dict())
            # Fair zero-history check before any supports.
            probe=scenario['support_queries'][0]['query'] if scenario['support_queries'] else '记忆'
            a=Retriever(store,encoder,cfg).retrieve(ns+'__static',probe)
            b=Retriever(store,encoder,cfg).retrieve(ns+'__dynamic',probe)
            same=(a['context'],a['ranked'])==(b['context'],b['ranked'])
            checks.append(dict(check='zero_history_parity',namespace_id=ns,passed=same))
            if not same: raise RuntimeError('Zero-history parity failed')
            for mode in modes:
                rid=ns+'__'+mode
                for support in scenario['support_queries']:
                    result=Retriever(store,encoder,cfg).retrieve(rid,support['query'])
                    store.record_event(rid,dict(result,event_id=support['query_id'],phase='support'))
        store.backup(out/'learned.sqlite')
        # Only now load evaluation questions and labels; retrieval gets text only.
        labels=json.loads(Path(args.labels).read_text(encoding='utf-8'))['namespaces']
        pending=[]
        for ns in namespaces:
            for mode in modes:
                rid=ns+'__'+mode; before=store.state_hash(ns,rid)
                for gold in labels[ns]:
                    result=Retriever(store,encoder,cfg).retrieve(rid,gold['query'])
                    pending.append((ns,mode,gold,result))
                    store.record_event(rid,dict(result,event_id=gold['query_id'],phase='query'))
                after=store.state_hash(ns,rid)
                checks.append(dict(check='frozen_query_state',run_id=rid,before=before,after=after,passed=before==after))
                if before!=after: raise RuntimeError('Frozen query changed learning state')
        # All embeddings are cached before model answering to avoid GPU swapping.
        for ns,mode,gold,result in pending:
            reader = read_evidence if args.profile=='compact' else answer
            value,response=reader(cache,result,gold['query'])
            row=dict(namespace_id=ns,mode=mode,query_id=gold['query_id'],question=gold['query'],answer=value,
                     retrieval=result,metrics={**evidence_metrics(result,gold),**answer_metrics(value['answer'],gold.get('answers',[]))},
                     generation_usage={k:response.get(k) for k in ['prompt_eval_count','eval_count','total_duration']})
            results.append(row)
            with (out/'results.jsonl').open('a',encoding='utf-8') as handle: handle.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(f"回答 {ns}/{mode}/{gold['query_id']}: {value['answer']}",flush=True)
        write_json(out/'export.json',{ns:store.export_state(ns) for ns in namespaces})
    summary={}
    for mode in modes:
        rows=[r for r in results if r['mode']==mode]
        summary[mode]={key:mean(row['metrics'][key] for row in rows) for key in rows[0]['metrics']}
    write_json(out/'summary.json',summary)
    write_json(out/'model_calls.json',cache.log)
    write_json(out/'checks.json',checks)
    write_json(out/'manifest.json',dict(config=asdict(cfg),models=cache.digests,data_sha256=sha256(Path(args.data).read_bytes()).hexdigest(),
        labels_sha256=sha256(Path(args.labels).read_bytes()).hexdigest(),formation=args.formation,linking='automatic_local_llm',
        cloud_calls=0,local_requests=sum(not r['cached'] for r in cache.log),cache_hits=sum(r['cached'] for r in cache.log),
        dataset_description=system.get('description',''),support_event_count=sum(len(s['support_queries']) for s in system['namespaces']),
        limitations=['仅本次明确列出的数据范围，不是完整论文分数','有支持问题时使用模拟共同检索反馈；无支持问题不能证明动态收益','尚未启用事实版本管理'],
        code_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
    from .report import write_report
    write_report(out,args.labels)
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('输出：',out)
    return 0


if __name__=='__main__': raise SystemExit(main())
